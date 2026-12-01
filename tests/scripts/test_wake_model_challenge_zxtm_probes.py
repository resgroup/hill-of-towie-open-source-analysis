import numpy as np
import pandas as pd
import pytest

pytest.importorskip("floris")

from floris import FlorisModel

from hot_open.wake_model_challenge.minute_data import yaw_misalignment
from hot_open.wake_model_challenge.zxtm import HALF_ANGLE_DEG, HUB_HEIGHT_M
from scripts.wake_model_challenge_2026.hot_floris import FARM_YAML_PATH, yaw_angles_for
from scripts.wake_model_challenge_2026.zxtm_probes import modelled_los_minutes


def _minute(*, wd: float, lidar_yaw_pos: float, up_yaw_pos: float = 270.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ws_raw": [8.0],
            "wd": [wd],
            "ti": [0.08],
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
