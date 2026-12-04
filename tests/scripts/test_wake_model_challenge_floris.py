import numpy as np
import pandas as pd
import pytest

pytest.importorskip("floris")

from floris import FlorisModel

from hot_open.wake_model_challenge.minute_data import (
    ACT_LIMIT_COL,
    POWER_COL,
    POWER_RED_COL,
    TOGGLE_COL,
    WD_COL,
    YAW_POS_COL,
    make_minute_df,
    yaw_misalignment,
)
from scripts.wake_model_challenge_2026.hot_floris import (
    FARM_YAML_PATH,
    FREE_STREAM_WTG,
    WINDOW_START,
    WTGS,
    filter_minutes,
    fit_ws_scale,
    load_hot_floris_model,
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


def test_fit_ws_scale_ignores_minutes_with_a_missing_value() -> None:
    """A gap in the measured power or in a model input must not stop the fit or change its answer."""
    rng = np.random.default_rng(0)
    ws_raw = rng.uniform(4, 12, size=200)

    def power_curve(ws: np.ndarray) -> np.ndarray:
        return np.clip(2300 * ((ws - 3) / 9) ** 3, 0, 2300)

    true_k = 0.93
    measured = power_curve(true_k * ws_raw)
    # where a value is missing, the other one is far from the truth, so using it would move the fit
    measured_with_gaps = np.where(np.arange(200) < 20, np.nan, measured)
    ws_with_gaps = np.where(np.arange(200) >= 180, np.nan, ws_raw)
    ws_with_gaps[:20] = 25.0
    measured_with_gaps[180:] = 0.0

    k = fit_ws_scale(modelled_power_fn=lambda k: power_curve(k * ws_with_gaps), measured_power=measured_with_gaps)

    assert k == pytest.approx(true_k, abs=1e-3)


@pytest.mark.parametrize("n_minutes", [0, 5])
def test_fit_ws_scale_raises_when_no_minute_is_usable(n_minutes: int) -> None:
    """With nothing to fit on, the error must say so, not report a NaN from the root finder."""
    with pytest.raises(ValueError, match=f"none of the {n_minutes} minutes"):
        fit_ws_scale(
            modelled_power_fn=lambda k: np.full(n_minutes, k * 1000.0), measured_power=np.full(n_minutes, np.nan)
        )


def test_run_floris_in_chunks_gives_the_powers_of_one_run() -> None:
    """Chunking bounds FLORIS's memory on long inputs; it must not change a power or the order of the rows."""
    fmodel, turbine_names = load_hot_floris_model(_t03_t07_metadata())
    n = 7
    rng = np.random.default_rng(1)
    yaw = rng.uniform(-15, 15, (n, 2))

    def run(*, chunk_size: int, yaw_angles: np.ndarray | None = yaw) -> pd.DataFrame:
        return run_floris(
            fmodel,
            turbine_names=turbine_names,
            wind_speeds=np.linspace(4, 14, n),
            wind_directions=np.linspace(195, 225, n),
            turbulence_intensities=np.linspace(0.04, 0.2, n),
            yaw_angles=yaw_angles,
            index=pd.date_range("2026-02-20", periods=n, freq="1min", tz="UTC"),
            chunk_size=chunk_size,
        )

    one_run = run(chunk_size=n)

    chunked = run(chunk_size=3)
    unyawed = run(chunk_size=3, yaw_angles=None)

    assert one_run["T03"].nunique() == n
    pd.testing.assert_frame_equal(chunked, one_run, rtol=1e-12)
    assert (unyawed["T03"] > one_run["T03"]).all()


def test_run_floris_with_no_minutes_returns_an_empty_frame() -> None:
    """No minutes is not an error: a filter that keeps nothing gives a frame with no rows."""
    fmodel, turbine_names = load_hot_floris_model(_t03_t07_metadata())

    power = run_floris(
        fmodel, turbine_names=turbine_names, wind_speeds=[], wind_directions=[], turbulence_intensities=[]
    )

    assert power.shape == (0, 2)
    assert list(power.columns) == turbine_names


def _minute_df(fl_df: pd.DataFrame) -> pd.DataFrame:
    return unpadded(make_minute_df(fl_df, free_stream_wtg=FREE_STREAM_WTG, wtgs=WTGS), fl_df=fl_df)


def test_filter_minutes_applies_each_selection_criterion() -> None:
    """Each minute below breaks one criterion; a regression in any of them changes which minutes are kept."""
    fl_df = one_hz_fl_df(wtgs=WTGS, start=WINDOW_START, n_minutes=10)

    def second_in(minute: int, second: int = 30) -> pd.Timestamp:
        return WINDOW_START + pd.Timedelta(minutes=minute, seconds=second)

    fl_df.loc[second_in(1), ("T03", TOGGLE_COL)] = 1.0  # one toggle-on second
    fl_df.loc[second_in(2), ("T07", TOGGLE_COL)] = np.nan  # toggle state missing for a second
    fl_df.loc[second_in(3), ("T07", POWER_RED_COL)] = 1.0  # reducing power for a second
    fl_df.loc[second_in(4), ("T01", ACT_LIMIT_COL)] = 2000.0  # curtailed for a second
    fl_df.loc[second_in(5), ("T03", POWER_COL)] = -5.0  # not producing for a second
    minute_wd = {6: 192.2, 7: 191.8, 8: 223.8, 9: 224.2}
    for minute, wd in minute_wd.items():
        in_minute = (fl_df.index >= second_in(minute, 0)) & (fl_df.index < second_in(minute + 1, 0))
        fl_df.loc[in_minute, ("T01", WD_COL)] = wd

    kept = filter_minutes(_minute_df(fl_df), toggle="off")

    expected_minutes = [0, 6, 8]
    assert list(kept.index) == [second_in(m, 0) for m in expected_minutes]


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
