import numpy as np
import pandas as pd
import pytest

pytest.importorskip("floris")

from floris import FlorisModel, TimeSeries

from hot_open.wake_model_challenge.minute_data import yaw_misalignment
from hot_open.wake_model_challenge.zxtm import HALF_ANGLE_DEG, HUB_HEIGHT_M, los_magnitude, probe_points
from scripts.wake_model_challenge_2026.hot_floris import FARM_YAML_PATH, FLORIS_TI_RANGE, yaw_angles_for
from scripts.wake_model_challenge_2026.zxtm_probes import modelled_los_minutes


def _minute(*, wd: float, lidar_yaw_pos: float, up_yaw_pos: float = 270.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "upstream_nacelle_wind_speed_ms": [8.0],
            "upstream_consensus_wind_direction_deg": [wd],
            "upstream_nacelle_ti": [0.08],
            "down_yaw_position": [lidar_yaw_pos],
            "up_yaw_misalignment": yaw_misalignment(yaw_pos=pd.Series([up_yaw_pos]), wd=pd.Series([wd])).to_numpy(),
        },
        index=pd.DatetimeIndex([pd.Timestamp("2026-02-20 01:00", tz="UTC")], name="timestamp"),
    )


def test_unwaked_lidar_in_uniform_flow_reads_u_cos_15() -> None:
    """FLORIS sampling at the probes gives u cos 15 deg on every one in uniform, unwaked flow."""
    fmodel = FlorisModel(FARM_YAML_PATH)
    fmodel.set(layout_x=[0.0], layout_y=[0.0], wind_shear=0.0)

    los = modelled_los_minutes(
        fmodel, turbine_names=["down"], df=_minute(wd=270.0, lidar_yaw_pos=270.0), k=1.0, lidar_wtg="down"
    )

    assert los.shape[0] == 1
    assert los.columns.names == ["range_m", "segment_height_m", "side"]
    np.testing.assert_allclose(los.to_numpy(), 8.0 * np.cos(np.deg2rad(HALF_ANGLE_DEG)), rtol=1e-6)


def test_yawed_upstream_turbine_slows_the_beam_its_wake_deflects_to() -> None:
    """A yawed upstream turbine must slow the beam on the side its wake deflects to.

    Wind from 270 deg, lidar turbine facing west, so its left beam is south. Upstream yaw position 260 deg
    pushes the wake south, so the left LOS drops and the right LOS rises against zero yaw.
    """
    fmodel = FlorisModel(FARM_YAML_PATH)
    fmodel.set(layout_x=[0.0, 400.0], layout_y=[0.0, 0.0])
    turbine_names = ["up", "down"]
    df = _minute(wd=270.0, lidar_yaw_pos=270.0, up_yaw_pos=260.0)

    yawed = modelled_los_minutes(
        fmodel,
        turbine_names=turbine_names,
        df=df,
        k=1.0,
        yaw_angles=yaw_angles_for(df=df, turbine_names=turbine_names, wtg="up"),
        lidar_wtg="down",
    ).iloc[0]
    unyawed = modelled_los_minutes(fmodel, turbine_names=turbine_names, df=df, k=1.0, lidar_wtg="down").iloc[0]

    for range_m in (126.0, 208.0):
        assert yawed[(range_m, HUB_HEIGHT_M, "Left")] < unyawed[(range_m, HUB_HEIGHT_M, "Left")]
        assert yawed[(range_m, HUB_HEIGHT_M, "Right")] > unyawed[(range_m, HUB_HEIGHT_M, "Right")]


def _los_one_floris_run_per_minute(
    fmodel: FlorisModel, *, df: pd.DataFrame, k: float, yaw: np.ndarray, lidar: int
) -> pd.DataFrame:
    """Return the reference: one FLORIS run per minute, sampled at that minute's probes only."""
    rotor_x, rotor_y = float(fmodel.layout_x[lidar]), float(fmodel.layout_y[lidar])
    rows = {}
    for i, (timestamp, row) in enumerate(df.iterrows()):
        fmodel.set(
            wind_data=TimeSeries(
                wind_directions=np.array([row["upstream_consensus_wind_direction_deg"]]),
                wind_speeds=np.array([k * max(row["upstream_nacelle_wind_speed_ms"], 0.0)]),
                turbulence_intensities=np.clip([row["upstream_nacelle_ti"]], *FLORIS_TI_RANGE),
            ),
            yaw_angles=yaw[i : i + 1],
        )
        points = probe_points(rotor_x=rotor_x, rotor_y=rotor_y, yaw_pos_deg=row["down_yaw_position"])
        u = fmodel.sample_flow_at_points(points["x"].to_numpy(), points["y"].to_numpy(), points["z"].to_numpy())[0]
        rows[timestamp] = pd.Series(
            los_magnitude(u=u, wd_deg=row["upstream_consensus_wind_direction_deg"], points=points), index=points.index
        )
    los = pd.concat(rows, axis=1).T
    los.index.name = df.index.name
    return los


@pytest.mark.parametrize("batch_size", [1, 3, 30])
def test_batched_minutes_give_the_same_los_as_one_floris_run_per_minute(batch_size: int) -> None:
    """Batching is only for speed: every minute must keep its own inflow, upstream yaw and probe positions."""
    fmodel = FlorisModel(FARM_YAML_PATH)
    fmodel.set(layout_x=[0.0, 400.0], layout_y=[0.0, 0.0])
    turbine_names = ["up", "down"]
    df = pd.DataFrame(
        {
            "upstream_nacelle_wind_speed_ms": [8.0, 6.5, 11.0, 9.0, -0.5, 7.0, 10.0],
            "upstream_consensus_wind_direction_deg": [270.0, 262.0, 275.0, 268.0, 270.0, 281.0, 259.0],
            "upstream_nacelle_ti": [0.08, 0.01, 0.15, 0.4, 0.1, 0.06, 0.12],
            "down_yaw_position": [270.0, 265.0, 271.0, 280.0, 270.0, 276.0, 262.0],
            "up_yaw_misalignment": [0.0, -10.0, 12.0, 5.0, 0.0, -18.0, 3.0],
        },
        index=pd.date_range("2026-02-20 01:00", periods=7, freq="1min", tz="UTC", name="timestamp"),
    )
    yaw = yaw_angles_for(df=df, turbine_names=turbine_names, wtg="up")
    expected = _los_one_floris_run_per_minute(fmodel, df=df, k=0.95, yaw=yaw, lidar=1)

    los = modelled_los_minutes(
        fmodel, turbine_names=turbine_names, df=df, k=0.95, yaw_angles=yaw, lidar_wtg="down", batch_size=batch_size
    )

    assert expected.nunique().gt(1).all()
    pd.testing.assert_frame_equal(los, expected, rtol=1e-12, check_freq=False)
