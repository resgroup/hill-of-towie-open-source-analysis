import numpy as np
import pandas as pd
import pytest

pytest.importorskip("floris")

from floris import FlorisModel
from geographiclib.geodesic import Geodesic

from hot_open.wedowind.minute_data import (
    ACT_LIMIT_COL,
    GEN_STATE_COL,
    POWER_COL,
    TOGGLE_COL,
    WD_COL,
    YAW_POS_COL,
    make_minute_df,
    yaw_misalignment,
)
from scripts.wedowind_wake_model_2026.hot_floris import (
    FARM_YAML_PATH,
    FREE_STREAM_WTG,
    WINDOW_START,
    WTGS,
    filter_minutes,
    fit_ws_scale,
    load_hot_floris_model,
    local_east_north,
    run_floris,
    yaw_angles_for,
)
from tests.synthetic_fastlog import one_hz_fl_df, unpadded

# from the Zenodo turbine metadata
T03_LAT_LON = (57.50206973, -3.088980479)
T07_LAT_LON = (57.50513302, -3.085850762)


def _t03_t07_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Name": ["T03", "T07"],
            "Latitude": [T03_LAT_LON[0], T07_LAT_LON[0]],
            "Longitude": [T03_LAT_LON[1], T07_LAT_LON[1]],
        }
    )


def test_local_east_north_keeps_t03_to_t07_distance_and_bearing() -> None:
    """The layout must place T07 about 389 m from T03 at a bearing of about 29 deg, as on the ground."""
    x, y = local_east_north(latitudes=[T03_LAT_LON[0], T07_LAT_LON[0]], longitudes=[T03_LAT_LON[1], T07_LAT_LON[1]])
    dx, dy = x[1] - x[0], y[1] - y[0]
    geodesic = Geodesic.WGS84.Inverse(*T03_LAT_LON, *T07_LAT_LON)

    assert np.hypot(dx, dy) == pytest.approx(geodesic["s12"], abs=0.1)
    assert np.degrees(np.arctan2(dx, dy)) % 360 == pytest.approx(geodesic["azi1"] % 360, abs=0.01)
    assert np.hypot(dx, dy) == pytest.approx(389, abs=5)
    assert np.degrees(np.arctan2(dx, dy)) % 360 == pytest.approx(29, abs=2)


def test_public_model_runs_and_waked_turbine_produces_less() -> None:
    """The committed farm and turbine yamls load, give finite power and T07 is waked by T03 from 209 deg."""
    fmodel, turbine_names = load_hot_floris_model(_t03_t07_metadata())
    power = run_floris(
        fmodel,
        turbine_names=turbine_names,
        wind_speeds=[6.0, 8.0, 10.0],
        wind_directions=[209.0, 209.0, 209.0],
        turbulence_intensities=[0.08, 0.08, 0.08],
    )

    assert power.shape == (3, 2)
    assert np.isfinite(power.to_numpy()).all()
    assert (power["T07"] < power["T03"]).all()


def test_fit_ws_scale_recovers_known_factor() -> None:
    """The zero-bias fit must recover the wind speed scale used to make the synthetic measurements."""
    rng = np.random.default_rng(0)
    ws_raw = rng.uniform(4, 12, size=200)

    def power_curve(ws: np.ndarray) -> np.ndarray:
        return np.clip(2300 * ((ws - 3) / 9) ** 3, 0, 2300)

    true_k = 0.93
    measured = power_curve(true_k * ws_raw)

    k = fit_ws_scale(modelled_power_fn=lambda k: power_curve(k * ws_raw), measured_power=measured)

    assert k == pytest.approx(true_k, abs=1e-3)


def _minute_df(fl_df: pd.DataFrame) -> pd.DataFrame:
    return unpadded(make_minute_df(fl_df, free_stream_wtg=FREE_STREAM_WTG, wtgs=WTGS), fl_df=fl_df)


def test_filter_minutes_applies_each_selection_criterion() -> None:
    """Each minute below breaks one criterion; a regression in any of them changes which minutes are kept."""
    fl_df = one_hz_fl_df(wtgs=WTGS, start=WINDOW_START, n_minutes=10)

    def second_in(minute: int, second: int = 30) -> pd.Timestamp:
        return WINDOW_START + pd.Timedelta(minutes=minute, seconds=second)

    fl_df.loc[second_in(1), ("T03", TOGGLE_COL)] = 1.0  # one toggle-on second
    fl_df.loc[second_in(2), ("T07", TOGGLE_COL)] = np.nan  # toggle state missing for a second
    fl_df.loc[second_in(3), ("T07", GEN_STATE_COL)] = "GeneratOut"  # off grid for a second
    fl_df.loc[second_in(4), ("T01", ACT_LIMIT_COL)] = 2000.0  # curtailed for a second
    fl_df.loc[second_in(5), ("T03", POWER_COL)] = -5.0  # not producing for a second
    minute_wd = {6: 192.2, 7: 191.8, 8: 223.8, 9: 224.2}
    for minute, wd in minute_wd.items():
        in_minute = (fl_df.index >= second_in(minute, 0)) & (fl_df.index < second_in(minute + 1, 0))
        fl_df.loc[in_minute, ("T01", WD_COL)] = wd

    kept = filter_minutes(_minute_df(fl_df), toggle="off")

    expected_minutes = [0, 6, 8]
    assert list(kept.index) == [second_in(m, 0) for m in expected_minutes]
    assert kept["ti"].between(0.03, 0.25).all()


def test_filter_minutes_raises_with_counts_when_nothing_survives() -> None:
    """An empty selection must fail loudly and say which filter step removed the minutes."""
    fl_df = one_hz_fl_df(wtgs=WTGS, start=WINDOW_START, n_minutes=3)
    fl_df[("T03", TOGGLE_COL)] = 1.0

    with pytest.raises(ValueError, match="toggle off all minute': 3"):
        filter_minutes(_minute_df(fl_df), toggle="off")


def test_yaw_angles_for_negates_misalignment_on_one_turbine_only() -> None:
    """FLORIS yaw is positive counter-clockwise, so the clockwise-positive measured misalignment is negated."""
    df = pd.DataFrame({"T03_yaw_misalignment": [-10.0, 5.0]})

    yaw = yaw_angles_for(df=df, turbine_names=["T01", "T03", "T07"], wtg="T03")

    np.testing.assert_array_equal(yaw, [[0.0, 10.0, 0.0], [0.0, -5.0, 0.0]])


def test_yaw_position_left_of_wind_deflects_wake_to_the_right() -> None:
    """With wind from 270 deg, a yaw position of 260 deg must push the wake south (-y), as on the real rotor.

    Pins the sign chain from measured yaw position through ``yaw_angles_for`` to FLORIS's wake deflection.
    The yawed upstream turbine must also lose power.
    """
    fmodel = FlorisModel(FARM_YAML_PATH)
    fmodel.set(layout_x=[0.0, 400.0, 400.0], layout_y=[0.0, 40.0, -40.0])
    turbine_names = ["up", "north", "south"]
    df = pd.DataFrame(
        {"up_yaw_misalignment": yaw_misalignment(yaw_pos=pd.Series([270.0, 260.0]), wd=pd.Series([270.0, 270.0]))}
    )

    power = run_floris(
        fmodel,
        turbine_names=turbine_names,
        wind_speeds=[8.0, 8.0],
        wind_directions=[270.0, 270.0],
        turbulence_intensities=[0.08, 0.08],
        yaw_angles=yaw_angles_for(df=df, turbine_names=turbine_names, wtg="up"),
    )

    unyawed, yawed = power.iloc[0], power.iloc[1]
    assert yawed["north"] > unyawed["north"]
    assert yawed["south"] < unyawed["south"]
    assert yawed["up"] < unyawed["up"]


def test_filter_minutes_toggle_on_needs_full_toggle_and_misalignment() -> None:
    """Toggle-on minutes need the toggle on every second on every turbine and a complete T03 misalignment."""
    fl_df = one_hz_fl_df(wtgs=WTGS, start=WINDOW_START, n_minutes=4)
    for wtg in WTGS:
        fl_df[(wtg, TOGGLE_COL)] = 1.0
    fl_df[("T03", YAW_POS_COL)] = 200.0

    def second_in(minute: int, second: int = 30) -> pd.Timestamp:
        return WINDOW_START + pd.Timedelta(minutes=minute, seconds=second)

    fl_df.loc[second_in(1), ("T07", TOGGLE_COL)] = 0.0  # one toggle-off second
    # a NaN left after the loader's forward fill: an explicit raw NaN or a logger outage
    fl_df.loc[second_in(2), ("T03", YAW_POS_COL)] = np.nan

    kept = filter_minutes(_minute_df(fl_df), toggle="on")

    assert list(kept.index) == [second_in(m, 0) for m in [0, 3]]
    np.testing.assert_allclose(kept["T03_yaw_misalignment"], -9.0)
