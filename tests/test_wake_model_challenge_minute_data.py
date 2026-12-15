from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hot_open.wake_model_challenge import minute_data
from hot_open.wake_model_challenge.minute_data import (
    ACT_LIMIT_COL,
    IN_PERIOD_COL,
    MAX_LEAD,
    MINUTE_TAGS,
    PERIOD_START_COL,
    POWER_COL,
    POWER_FFILL_LIMIT_S,
    POWER_RED_COL,
    TI_WINDOW,
    TOGGLE_COL,
    UPSTREAM_SCORED_COL,
    UPSTREAM_YAW_MISALIGNMENT_COL,
    WD_COL,
    WS_COL,
    YAW_POS_COL,
    check_data_present,
    day_blocks,
    days_without_power,
    fastlog_dir_for,
    fill_short_direction_gaps,
    load_period_fl_df,
    make_minute_df,
    minute_df_for_period,
    normal_minutes,
    pair_minute_df,
    rolling_circular_mean_degrees,
    rolling_turbulence_intensity,
    scoring_minute_df,
    upstream_minute_df,
    yaw_misalignment,
)
from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_NORMAL_COL,
    DOWNSTREAM_POWER_COL,
    PAIR_COL,
    PAIRS_BY_NAME,
    SCORING_PERIODS,
    TIMESTAMP_COL,
    UPSTREAM_NORMAL_COL,
    UPSTREAM_POWER_COL,
    submission_timestamps,
)
from tests.synthetic_fastlog import PAD, one_hz_fl_df, unpadded, write_filestore_with_a_logging_pause

WINDOW_START = pd.Timestamp("2026-02-20 00:00", tz="UTC")
WTGS = ["T01", "T03", "T07"]


def test_check_data_present_names_turbine_and_day() -> None:
    """A day with no power for one turbine must be a hard error naming that turbine and day."""
    index = pd.date_range(WINDOW_START, periods=3, freq="D", name="timestamp")
    fl_df = pd.concat(
        {wtg: pd.DataFrame({POWER_COL: [800.0, 800.0, 800.0]}, index=index) for wtg in WTGS},
        axis=1,
    )
    fl_df.loc[index[1], ("T07", POWER_COL)] = np.nan

    with pytest.raises(ValueError, match="T07 on 2026-02-21"):
        check_data_present(fl_df, wtgs=WTGS, start_dt=index[0], end_dt_excl=index[-1] + pd.Timedelta(days=1))


def test_fill_short_direction_gaps_wraps_north_and_skips_long_gaps() -> None:
    """A short gap across north must fill the short way round; a gap of 10 minutes or more stays NaN."""
    index = pd.date_range(WINDOW_START, periods=30, freq="1min")
    wd = pd.Series(np.nan, index=index)
    wd.iloc[0], wd.iloc[4] = 350.0, 10.0  # 3-minute gap across north
    wd.iloc[5:10] = 20.0
    wd.iloc[20:] = 40.0  # 10-minute gap from minute 10 to 19

    filled = fill_short_direction_gaps(wd)

    np.testing.assert_allclose(filled.iloc[:5], [350.0, 355.0, 0.0, 5.0, 10.0], atol=1e-9)
    assert filled.iloc[10:20].isna().all()
    assert (filled.iloc[20:] == 40.0).all()


def test_rolling_turbulence_intensity_is_ten_minute_std_over_mean() -> None:
    """TI must be the 1 Hz std over mean of the centred 10-minute window, not of a single minute."""
    index = pd.date_range(WINDOW_START, periods=30 * 60, freq="1s")
    ws = pd.Series(np.where(np.arange(len(index)) // 60 % 2 == 0, 7.0, 9.0), index=index)  # alternates each minute
    at = pd.DatetimeIndex([WINDOW_START + pd.Timedelta(minutes=15)])

    ti = rolling_turbulence_intensity(ws, at=at)

    window = ws[(ws.index > at[0] - pd.Timedelta(minutes=5)) & (ws.index <= at[0] + pd.Timedelta(minutes=5))]
    assert ti.iloc[0] == pytest.approx(window.std() / window.mean())
    assert ti.iloc[0] == pytest.approx(1.0 / 8.0, rel=0.01)


def test_yaw_misalignment_wraps_across_north() -> None:
    """Yaw position minus wind direction must take the short way round north, keeping its sign."""
    misalignment = yaw_misalignment(yaw_pos=pd.Series([5.0, 355.0, 200.0]), wd=pd.Series([355.0, 5.0, 209.0]))

    np.testing.assert_allclose(misalignment, [10.0, -10.0, -9.0])


def test_rolling_circular_mean_degrees_averages_across_north() -> None:
    """Directions either side of north must average to north, not to 180 deg; part-empty edge windows give NaN."""
    index = pd.date_range(WINDOW_START, periods=20 * 60, freq="1s")
    wd = pd.Series(np.tile([350.0, 10.0], len(index) // 2), index=index)

    smoothed = rolling_circular_mean_degrees(wd, window=pd.Timedelta(minutes=5))

    middle = smoothed.iloc[5 * 60 : 15 * 60]
    np.testing.assert_allclose((middle + 180) % 360 - 180, 0.0, atol=1e-6)
    assert np.isnan(smoothed.iloc[0])  # half-empty window at the edge


def test_make_minute_df_takes_the_free_stream_from_any_turbine_and_needs_no_toggle_tag() -> None:
    """Scoring-day fastlog has no toggle tag and no T01, so the truth builder takes direction and speed from T03."""
    fl_df = (
        one_hz_fl_df(wtgs=WTGS, start=WINDOW_START, n_minutes=2)
        .drop(columns=["T01"], level=0)
        .drop(columns=TOGGLE_COL, level=1)
    )
    fl_df[("T03", WD_COL)] = 215.0
    fl_df[("T03", WS_COL)] = 9.0

    minute_df = make_minute_df(fl_df, free_stream_wtg="T03", wtgs=["T03", "T07"])

    middle = minute_df.loc[WINDOW_START : WINDOW_START + pd.Timedelta(minutes=1)]
    np.testing.assert_allclose(middle["upstream_consensus_wind_direction_deg"], 215.0)
    np.testing.assert_allclose(middle["upstream_nacelle_wind_speed_ms"], 9.0)
    assert middle[["T03_normal", "T07_normal"]].all().all()
    assert not any("toggle" in col or col.startswith("T01") for col in minute_df.columns)


def test_make_minute_df_yaw_position_is_circular_mean_and_needs_every_second() -> None:
    """The yaw position that orients the ZXTM cone must average across north and be NaN with a missing second."""
    fl_df = one_hz_fl_df(wtgs=WTGS, start=WINDOW_START, n_minutes=2)
    first_minute = (fl_df.index >= WINDOW_START) & (fl_df.index < WINDOW_START + pd.Timedelta(minutes=1))
    fl_df.loc[first_minute, ("T07", YAW_POS_COL)] = np.tile([350.0, 10.0], first_minute.sum() // 2)
    fl_df.loc[WINDOW_START + pd.Timedelta(minutes=1, seconds=30), ("T07", YAW_POS_COL)] = np.nan

    minute_df = unpadded(make_minute_df(fl_df, free_stream_wtg="T01", wtgs=WTGS), fl_df=fl_df)

    first = minute_df["T07_yaw_position"].iloc[0]
    assert min(first, 360 - first) == pytest.approx(0, abs=1e-6)
    assert np.isnan(minute_df["T07_yaw_position"].iloc[1])
    assert minute_df["T03_yaw_position"].iloc[1] == pytest.approx(209.0)


def _status_frame(*, power: float, act_limit: float) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    index = pd.date_range("2026-07-31 00:00", periods=180, freq="1s", tz="UTC")
    return index, pd.DataFrame({POWER_COL: power, ACT_LIMIT_COL: act_limit, POWER_RED_COL: 0.0}, index=index)


def test_normal_minutes_need_power_and_rated_act_limit_every_second() -> None:
    """One second below rated or without power spoils its minute; a missing ActLimit counts as not limited."""
    index, d = _status_frame(power=600.0, act_limit=2300.0)
    d.loc[index[70], ACT_LIMIT_COL] = 2299.0
    d.loc[index[130], POWER_COL] = 0.0
    d.loc[index[:60], ACT_LIMIT_COL] = np.nan

    assert normal_minutes(d, wtg="T14").tolist() == [True, False, False]


@pytest.mark.parametrize("wtg", ["T14", "T11"])
def test_normal_minutes_need_the_power_reduction_flag_clear_every_second(wtg: str) -> None:
    """One second with PowerRed set spoils its minute on any turbine; a missing PowerRed counts as not limited."""
    index, d = _status_frame(power=600.0, act_limit=2300.0)
    d.loc[index[70], POWER_RED_COL] = 1.0
    d.loc[index[120:], POWER_RED_COL] = np.nan

    assert normal_minutes(d, wtg=wtg).tolist() == [True, False, True]


def test_normal_minutes_for_t11_ignore_act_limit() -> None:
    """T11's ActLimit follows its power, so only its power reduction flag says it is limited."""
    index, d = _status_frame(power=600.0, act_limit=610.0)
    d.loc[index[70], ACT_LIMIT_COL] = 590.0

    assert normal_minutes(d, wtg="T11").tolist() == [True, True, True]
    assert normal_minutes(d, wtg="T14").tolist() == [False, False, False]


def test_fastlog_dir_for_returns_the_first_directory_with_the_turbine_day(tmp_path: Path) -> None:
    """A turbine's period is read from the first directory holding its serial and day; none is a clear error."""
    day = pd.Timestamp("2026-02-20", tz="UTC")
    first, second = tmp_path / "a", tmp_path / "b"
    (first / "FL" / "HOT" / "2304516" / "2026-02-20").mkdir(parents=True)
    (second / "FL" / "HOT" / "2304512" / "2026-02-20").mkdir(parents=True)

    assert fastlog_dir_for("T03", day=day, fastlog_dirs=[first, second]) == second
    assert fastlog_dir_for("T07", day=day, fastlog_dirs=[first, second]) == first
    with pytest.raises(FileNotFoundError, match=r"T11 \(2304520\) on 2026-02-20"):
        fastlog_dir_for("T11", day=day, fastlog_dirs=[first, second])


def test_load_period_fl_df_loads_from_midnight_and_forward_fills_status_and_power(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Status tags the loader dropped fill forward without limit; power only across a short logging pause."""
    start = pd.Timestamp("2026-02-20 03:00", tz="UTC")
    end_excl = start + pd.Timedelta(minutes=5)
    (tmp_path / "FL" / "HOT" / "2304512" / "2026-02-20").mkdir(parents=True)
    calls = []

    def fake_load(*, data_dir: Path, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
        calls.append((data_dir, start_dt, end_dt_excl))
        index = pd.date_range(start_dt, end_dt_excl, freq="1s", inclusive="left")
        d = pd.DataFrame({POWER_COL: 800.0, ACT_LIMIT_COL: 2300.0, POWER_RED_COL: 0.0}, index=index)
        d.loc[index[100:], [ACT_LIMIT_COL, POWER_RED_COL]] = np.nan
        d.loc[index[200 : 200 + POWER_FFILL_LIMIT_S + 2], POWER_COL] = np.nan
        return pd.concat({"T03": d}, axis=1)

    monkeypatch.setattr(minute_data, "load_hot_fl_data", fake_load)

    fl_df = load_period_fl_df(["T03"], start_dt=start, end_dt_excl=end_excl, fastlog_dirs=[tmp_path])

    assert calls == [(tmp_path, pd.Timestamp("2026-02-20 00:00", tz="UTC"), end_excl + TI_WINDOW)]
    assert fl_df[("T03", ACT_LIMIT_COL)].eq(2300.0).all()
    assert fl_df[("T03", POWER_RED_COL)].eq(0.0).all()
    assert fl_df[("T03", POWER_COL)].isna().sum() == 2


@pytest.mark.parametrize("previous_day_exists", [True, False])
def test_load_period_fl_df_reads_the_previous_day_only_if_it_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, previous_day_exists: bool
) -> None:
    """A period from midnight on the first day of the data must not ask the loader for a day that is not there."""
    start = pd.Timestamp("2026-01-01 00:00", tz="UTC")
    (tmp_path / "FL" / "HOT" / "2304512" / "2026-01-01").mkdir(parents=True)
    if previous_day_exists:
        (tmp_path / "FL" / "HOT" / "2304512" / "2025-12-31").mkdir(parents=True)
    calls = []

    def fake_load(*, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
        calls.append(start_dt)
        index = pd.date_range(start_dt, end_dt_excl, freq="1s", inclusive="left")
        d = pd.DataFrame({POWER_COL: 800.0, ACT_LIMIT_COL: 2300.0, POWER_RED_COL: 0.0}, index=index)
        return pd.concat({"T03": d}, axis=1)

    monkeypatch.setattr(minute_data, "load_hot_fl_data", fake_load)

    load_period_fl_df(["T03"], start_dt=start, end_dt_excl=start + pd.Timedelta(minutes=5), fastlog_dirs=[tmp_path])

    assert calls == [start - pd.Timedelta(days=1) if previous_day_exists else start]


def test_upstream_minute_df_flags_the_minutes_that_pass_the_upstream_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each minute below breaks one part of the upstream filter; gaps stay NaN and the row is still returned."""
    pair = PAIRS_BY_NAME["T03->T07"]
    start = WINDOW_START + pd.Timedelta(hours=1)
    fl_df = one_hz_fl_df(wtgs=["T03"], start=start, n_minutes=6)
    fl_df[("T03", POWER_RED_COL)] = 0.0
    fl_df[("T03", WD_COL)] = 210.0

    def minute(n: int) -> slice:
        return slice(start + pd.Timedelta(minutes=n), start + pd.Timedelta(minutes=n, seconds=59))

    fl_df.loc[minute(1), ("T03", WD_COL)] = 230.0
    fl_df.loc[minute(2), ("T03", POWER_COL)] = 2290.0
    fl_df.loc[minute(3), ("T03", POWER_RED_COL)] = 1.0
    fl_df.loc[minute(4), ("T03", POWER_COL)] = 100.0
    monkeypatch.setattr(minute_data, "load_period_fl_df", lambda *_, **__: fl_df)

    minute_df = upstream_minute_df(
        pair, start_dt=start, end_dt_excl=start + pd.Timedelta(minutes=6), fastlog_dirs=[tmp_path]
    )

    assert minute_df.index.name == TIMESTAMP_COL
    assert len(minute_df) == 6
    assert minute_df[UPSTREAM_SCORED_COL].tolist() == [True, False, False, False, False, True]
    assert minute_df[UPSTREAM_NORMAL_COL].tolist() == [True, True, True, False, True, True]
    assert not any(col.startswith("T03_") for col in minute_df.columns)
    assert (minute_df[PAIR_COL] == pair.name).all()


def test_scoring_minute_df_has_one_row_per_submission_minute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The table must line up with the submission template so predictions can be written straight into it."""

    def fake_load(  # noqa: PLR0913
        wtgs: list[str],
        *,
        start_dt: pd.Timestamp,
        end_dt_excl: pd.Timestamp,
        fastlog_dirs: list[Path],
        extra_tags: tuple[str, ...] = (),
        allow_missing_days: bool = False,
    ) -> pd.DataFrame:
        assert fastlog_dirs == [tmp_path]
        assert not extra_tags
        assert not allow_missing_days
        n_minutes = int((end_dt_excl - start_dt) / pd.Timedelta(minutes=1))
        fl_df = one_hz_fl_df(wtgs=wtgs, start=start_dt, n_minutes=n_minutes)
        fl_df[(wtgs[0], POWER_RED_COL)] = 0.0
        return fl_df

    monkeypatch.setattr(minute_data, "load_period_fl_df", fake_load)

    minute_df = scoring_minute_df(fastlog_dirs=[tmp_path])

    assert minute_df.index.equals(submission_timestamps())
    assert minute_df[IN_PERIOD_COL].all()
    assert set(minute_df[PAIR_COL]) == set(PAIRS_BY_NAME)
    assert minute_df[UPSTREAM_POWER_COL].notna().all()
    assert minute_df[UPSTREAM_YAW_MISALIGNMENT_COL].notna().all()
    assert not any(col.startswith(("T03_", "T07_", "T11_")) for col in minute_df.columns)
    assert minute_df["upstream_nacelle_wind_speed_ms"].notna().all()
    assert pd.Timedelta(0) < PAD


def test_pair_minute_df_names_a_training_table_like_the_scoring_inputs_and_truth() -> None:
    """Training features must come out under the same names as the scoring-day inputs, and power as in the truth."""
    fl_df = one_hz_fl_df(wtgs=["T03", "T07", "T01"], start=WINDOW_START, n_minutes=3)
    fl_df[("T03", TOGGLE_COL)] = 1.0
    minute_df = make_minute_df(fl_df, free_stream_wtg="T03", wtgs=["T03", "T07", "T01"])

    renamed = pair_minute_df(minute_df, pair=PAIRS_BY_NAME["T03->T07"])

    pd.testing.assert_series_equal(renamed[UPSTREAM_POWER_COL], minute_df["T03_power"], check_names=False)
    pd.testing.assert_series_equal(renamed[DOWNSTREAM_POWER_COL], minute_df["T07_power"], check_names=False)
    assert {UPSTREAM_NORMAL_COL, DOWNSTREAM_NORMAL_COL, UPSTREAM_YAW_MISALIGNMENT_COL, "upstream_toggle_on"} <= set(
        renamed.columns
    )
    assert "downstream_yaw_position_deg" in renamed.columns
    assert "T01_power" in renamed.columns
    assert not any(col.startswith(("T03_", "T07_")) for col in renamed.columns)


def test_pair_minute_df_flags_training_minutes_as_the_scoring_day_table_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A training table must carry the upstream filter flag the scoring-day table has, computed the same way."""
    pair = PAIRS_BY_NAME["T03->T07"]
    start = WINDOW_START + pd.Timedelta(hours=1)
    end_excl = start + pd.Timedelta(minutes=6)
    fl_df = one_hz_fl_df(wtgs=["T03", "T07"], start=start, n_minutes=6)

    def minute(n: int) -> slice:
        return slice(start + pd.Timedelta(minutes=n), start + pd.Timedelta(minutes=n, seconds=59))

    fl_df.loc[minute(1), ("T03", WD_COL)] = 230.0
    fl_df.loc[minute(2), ("T03", POWER_COL)] = 2290.0
    fl_df.loc[minute(3), ("T03", POWER_RED_COL)] = 1.0
    fl_df.loc[minute(4), ("T03", POWER_COL)] = 100.0
    fl_df.loc[minute(5), ("T07", POWER_RED_COL)] = 1.0  # the downstream turbine is not part of the upstream filter
    monkeypatch.setattr(minute_data, "load_period_fl_df", lambda wtgs, **_: fl_df[list(wtgs)])

    training = pair_minute_df(
        minute_df_for_period(
            ["T03", "T07"], free_stream_wtg="T03", start_dt=start, end_dt_excl=end_excl, fastlog_dirs=[tmp_path]
        ),
        pair=pair,
    )
    scoring_day = upstream_minute_df(pair, start_dt=start, end_dt_excl=end_excl, fastlog_dirs=[tmp_path])

    assert training[UPSTREAM_SCORED_COL].tolist() == [True, False, False, False, False, True]
    pd.testing.assert_series_equal(training[UPSTREAM_SCORED_COL], scoring_day[UPSTREAM_SCORED_COL])
    pd.testing.assert_series_equal(
        pair_minute_df(training, pair=pair)[UPSTREAM_SCORED_COL], training[UPSTREAM_SCORED_COL]
    )
    without_attrs = training.drop(columns=UPSTREAM_SCORED_COL)
    without_attrs.attrs = {}
    pd.testing.assert_series_equal(
        pair_minute_df(without_attrs, pair=pair)[UPSTREAM_SCORED_COL], training[UPSTREAM_SCORED_COL]
    )


def test_pair_minute_df_leaves_out_the_upstream_flag_when_it_cannot_be_the_scoring_day_one() -> None:
    """The flag needs the upstream turbine's own direction and wind speed, so no flag is better than a wrong one."""
    pair = PAIRS_BY_NAME["T03->T07"]
    fl_df = one_hz_fl_df(wtgs=["T01", "T03", "T07"], start=WINDOW_START, n_minutes=3)

    other_free_stream = make_minute_df(fl_df, free_stream_wtg="T01", wtgs=["T03", "T07"])
    no_upstream = make_minute_df(fl_df, free_stream_wtg="T03", wtgs=["T07"])

    assert UPSTREAM_SCORED_COL not in pair_minute_df(other_free_stream, pair=pair).columns
    assert UPSTREAM_SCORED_COL not in pair_minute_df(no_upstream, pair=pair).columns


def test_scoring_minute_df_lead_adds_minutes_before_each_period(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lagged inputs need minutes before each period; selecting IN_PERIOD_COL must give the template rows back."""

    def fake_load(wtgs: list[str], *, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
        fl_df = one_hz_fl_df(
            wtgs=wtgs, start=start_dt, n_minutes=int((end_dt_excl - start_dt) / pd.Timedelta(minutes=1))
        )
        fl_df[(wtgs[0], POWER_RED_COL)] = 0.0
        return fl_df

    monkeypatch.setattr(minute_data, "load_period_fl_df", fake_load)
    lead = pd.Timedelta(minutes=5)

    minute_df = scoring_minute_df(fastlog_dirs=[Path()], lead=lead)

    assert minute_df.index[minute_df[IN_PERIOD_COL]].equals(submission_timestamps())
    assert (~minute_df[IN_PERIOD_COL]).sum() == 5 * len(SCORING_PERIODS)
    assert minute_df.index[0] == SCORING_PERIODS[0][0] - lead
    period_starts = [start for start, _, _ in SCORING_PERIODS]
    assert minute_df[PERIOD_START_COL].drop_duplicates().tolist() == period_starts
    first_rows = minute_df.groupby(PERIOD_START_COL)[UPSTREAM_POWER_COL].shift(1).isna()
    assert minute_df.index[first_rows].tolist() == [start - lead for start in period_starts]
    with pytest.raises(ValueError, match="lead must be"):
        scoring_minute_df(fastlog_dirs=[Path()], lead=MAX_LEAD + pd.Timedelta(minutes=1))
    with pytest.raises(ValueError, match="whole number of minutes"):
        scoring_minute_df(fastlog_dirs=[Path()], lead=pd.Timedelta(seconds=30))


def test_scoring_minute_df_trail_adds_minutes_after_each_period(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inputs from after a minute need minutes after each period, with or without a lead."""

    def fake_load(wtgs: list[str], *, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
        fl_df = one_hz_fl_df(
            wtgs=wtgs, start=start_dt, n_minutes=int((end_dt_excl - start_dt) / pd.Timedelta(minutes=1))
        )
        fl_df[(wtgs[0], POWER_RED_COL)] = 0.0
        return fl_df

    monkeypatch.setattr(minute_data, "load_period_fl_df", fake_load)
    lead, trail = pd.Timedelta(minutes=2), pd.Timedelta(minutes=3)

    minute_df = scoring_minute_df(fastlog_dirs=[Path()], lead=lead, trail=trail)

    assert minute_df.index[minute_df[IN_PERIOD_COL]].equals(submission_timestamps())
    assert (~minute_df[IN_PERIOD_COL]).sum() == 5 * len(SCORING_PERIODS)
    last_rows = minute_df.groupby(PERIOD_START_COL)[UPSTREAM_POWER_COL].shift(-1).isna()
    assert minute_df.index[last_rows].tolist() == [
        end_excl - pd.Timedelta(minutes=1) + trail for _, end_excl, _ in SCORING_PERIODS
    ]
    with pytest.raises(ValueError, match="trail must be"):
        scoring_minute_df(fastlog_dirs=[Path()], trail=MAX_LEAD + pd.Timedelta(minutes=1))


def test_make_minute_df_normal_flag_is_the_scorers() -> None:
    """There is one normal-operation rule: the minute table's flag must be ``normal_minutes``, T11's rule included."""
    fl_df = one_hz_fl_df(wtgs=["T11", "T14"], start=WINDOW_START, n_minutes=3)
    fl_df[("T11", ACT_LIMIT_COL)] = 810.0
    fl_df.loc[WINDOW_START + pd.Timedelta(minutes=1, seconds=30), ("T14", POWER_RED_COL)] = 1.0
    fl_df[("T14", "GenState_GenState")] = "SmallOnGrd"

    minute_df = unpadded(make_minute_df(fl_df, free_stream_wtg="T11", wtgs=["T11", "T14"]), fl_df=fl_df)

    assert minute_df["T11_normal"].tolist() == [True, True, True]
    assert minute_df["T14_normal"].tolist() == [True, False, True]
    for wtg in ("T11", "T14"):
        expected = unpadded(normal_minutes(pd.DataFrame(fl_df[wtg]), wtg=wtg).to_frame(), fl_df=fl_df)[0]
        assert minute_df[f"{wtg}_normal"].tolist() == expected.tolist()


def test_day_blocks_cut_at_midnights_and_cover_the_period() -> None:
    """Blocks must tile the period with no gap or overlap, each at most ``max_days`` long."""
    start = pd.Timestamp("2026-02-01 06:00", tz="UTC")
    end_excl = pd.Timestamp("2026-02-06 03:00", tz="UTC")

    blocks = day_blocks(start, end_excl, max_days=2)

    assert blocks == [
        (start, pd.Timestamp("2026-02-03", tz="UTC")),
        (pd.Timestamp("2026-02-03", tz="UTC"), pd.Timestamp("2026-02-05", tz="UTC")),
        (pd.Timestamp("2026-02-05", tz="UTC"), end_excl),
    ]
    assert day_blocks(start, start + pd.Timedelta(hours=1), max_days=2) == [(start, start + pd.Timedelta(hours=1))]


@pytest.mark.parametrize("max_days", [0, -1])
def test_day_blocks_rejects_a_block_size_below_one_day(max_days: int) -> None:
    """A block size below one day would never reach the end of the period."""
    start = pd.Timestamp("2026-02-01", tz="UTC")

    with pytest.raises(ValueError, match="max_days must be at least 1"):
        day_blocks(start, start + pd.Timedelta(days=3), max_days=max_days)


def test_minute_df_for_period_gives_the_same_rows_whatever_the_block_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading in blocks must not change any minute, including those either side of a block edge."""
    start = pd.Timestamp("2026-02-19 23:30", tz="UTC")
    n_minutes = 60
    end_excl = start + pd.Timedelta(minutes=n_minutes)
    whole = one_hz_fl_df(wtgs=["T03", "T07"], start=start, n_minutes=n_minutes)
    rng = np.random.default_rng(0)
    for wtg in ("T03", "T07"):
        whole[(wtg, WS_COL)] = 8.0 + rng.normal(0, 0.5, len(whole))
        whole[(wtg, WD_COL)] = (358.0 + np.linspace(0, 6, len(whole))) % 360
    calls = []

    def fake_load(  # noqa: PLR0913
        wtgs: list[str],
        *,
        start_dt: pd.Timestamp,
        end_dt_excl: pd.Timestamp,
        fastlog_dirs: list[Path],
        extra_tags: tuple[str, ...] = (),
        allow_missing_days: bool = False,
    ) -> pd.DataFrame:
        assert fastlog_dirs == [tmp_path]
        assert not extra_tags
        assert not allow_missing_days
        calls.append((start_dt, end_dt_excl))
        keep = (whole.index >= start_dt - PAD) & (whole.index < end_dt_excl + PAD)
        return whole.loc[keep, wtgs]

    monkeypatch.setattr(minute_data, "load_period_fl_df", fake_load)

    def build() -> pd.DataFrame:
        return minute_df_for_period(
            ["T03", "T07"], free_stream_wtg="T03", start_dt=start, end_dt_excl=end_excl, fastlog_dirs=[tmp_path]
        )

    one_block = build()
    monkeypatch.setattr(minute_data, "MAX_LOAD_DAYS", 1)
    monkeypatch.setattr(minute_data, "day_blocks", lambda s, e: day_blocks(s, e, max_days=1))
    two_blocks = build()

    midnight = pd.Timestamp("2026-02-20", tz="UTC")
    assert calls == [(start, end_excl), (start, midnight), (midnight, end_excl)]
    assert len(one_block) == n_minutes
    assert one_block.index.name == TIMESTAMP_COL
    pd.testing.assert_frame_equal(one_block, two_blocks)
    assert (
        one_block[
            [
                "upstream_nacelle_wind_speed_ms",
                "upstream_consensus_wind_direction_deg",
                "upstream_nacelle_ti",
                "T07_power",
            ]
        ]
        .notna()
        .all(axis=None)
    )


def test_toggle_flags_stay_boolean_when_a_block_has_no_toggle_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """``predictions[minutes["upstream_toggle_on"]]`` must work, so a block without the tag gives False, not NaN."""
    start = pd.Timestamp("2026-02-19 23:58", tz="UTC")
    end_excl = pd.Timestamp("2026-02-20 00:02", tz="UTC")
    midnight = pd.Timestamp("2026-02-20", tz="UTC")

    def fake_load(wtgs: list[str], *, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
        fl_df = one_hz_fl_df(
            wtgs=wtgs, start=start_dt, n_minutes=int((end_dt_excl - start_dt) / pd.Timedelta(minutes=1))
        )
        fl_df[("T03", TOGGLE_COL)] = 1.0
        return fl_df.drop(columns=[("T03", TOGGLE_COL)]) if start_dt >= midnight else fl_df

    monkeypatch.setattr(minute_data, "load_period_fl_df", fake_load)
    monkeypatch.setattr(minute_data, "day_blocks", lambda s, e: day_blocks(s, e, max_days=1))

    minutes = pair_minute_df(
        minute_df_for_period(
            ["T03"], free_stream_wtg="T03", start_dt=start, end_dt_excl=end_excl, extra_tags=[TOGGLE_COL]
        ),
        pair=PAIRS_BY_NAME["T03->T07"],
    )

    assert minutes["upstream_toggle_on"].dtype == bool
    assert minutes["upstream_toggle_off"].dtype == bool
    assert minutes["upstream_toggle_on"].tolist() == [True, True, False, False]
    assert not minutes["upstream_toggle_off"].any()
    assert len(minutes[minutes["upstream_toggle_on"]]) == 2
    assert minutes["upstream_toggle_mean"].isna().tolist() == [False, False, True, True]


def test_load_period_fl_df_loads_only_the_minute_tags_and_any_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading every turbine tag is several times slower, so only what the minute table needs is asked for."""
    start = pd.Timestamp("2026-02-20 03:00", tz="UTC")
    (tmp_path / "FL" / "HOT" / "2304512" / "2026-02-20").mkdir(parents=True)
    asked = []

    def fake_load(*, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, tags: list[str], **_: object) -> pd.DataFrame:
        asked.append(tags)
        index = pd.date_range(start_dt, end_dt_excl, freq="1s", inclusive="left")
        return pd.concat({"T03": pd.DataFrame(dict.fromkeys(tags, 1.0), index=index)}, axis=1)

    monkeypatch.setattr(minute_data, "load_hot_fl_data", fake_load)

    load_period_fl_df(
        ["T03"],
        start_dt=start,
        end_dt_excl=start + pd.Timedelta(minutes=5),
        fastlog_dirs=[tmp_path],
        extra_tags=[TOGGLE_COL],
    )

    assert asked == [[*MINUTE_TAGS, TOGGLE_COL]]


def _two_day_loader(monkeypatch: pytest.MonkeyPatch, *, start_dt: pd.Timestamp, gap_wtg: str | None) -> None:
    """Replace the fastlog loader with steady data in which ``gap_wtg`` has nothing on the second day."""
    second_day = start_dt.floor("D") + pd.Timedelta(days=1)

    def fake_load(
        *, wtg_numbers: list[int], start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object
    ) -> pd.DataFrame:
        wtg = f"T{wtg_numbers[0]:02d}"
        n_minutes = int((end_dt_excl - start_dt) / pd.Timedelta(minutes=1))
        fl_df = one_hz_fl_df(wtgs=[wtg], start=start_dt, n_minutes=n_minutes)
        fl_df = fl_df.loc[(fl_df.index >= start_dt) & (fl_df.index < end_dt_excl)]
        if wtg == gap_wtg:
            fl_df = fl_df.loc[(fl_df.index < second_day) | (fl_df.index >= second_day + pd.Timedelta(days=1))]
        return fl_df

    monkeypatch.setattr(minute_data, "load_hot_fl_data", fake_load)


def test_a_day_without_power_stops_the_load_unless_missing_days_are_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A training period may hold a day with no data for one turbine; only that turbine's day may go empty."""
    start = pd.Timestamp("2026-02-28 22:00", tz="UTC")
    end_excl = pd.Timestamp("2026-03-02 02:00", tz="UTC")
    second_day = pd.Timestamp("2026-03-01", tz="UTC")
    for serial in ("2304512", "2304516"):
        (tmp_path / "FL" / "HOT" / serial / "2026-02-28").mkdir(parents=True)
    _two_day_loader(monkeypatch, start_dt=start, gap_wtg="T07")

    def build(*, allow_missing_days: bool) -> pd.DataFrame:
        return minute_df_for_period(
            ["T03", "T07"],
            free_stream_wtg="T03",
            start_dt=start,
            end_dt_excl=end_excl,
            fastlog_dirs=[tmp_path],
            allow_missing_days=allow_missing_days,
        )

    with pytest.raises(ValueError, match="no fastlog power data for T07 on 2026-03-01"):
        build(allow_missing_days=False)

    minute_df = build(allow_missing_days=True)

    in_gap = (minute_df.index >= second_day) & (minute_df.index < second_day + pd.Timedelta(days=1))
    assert len(minute_df) == int((end_excl - start) / pd.Timedelta(minutes=1))
    assert minute_df.loc[in_gap, "T07_power"].isna().all()
    assert not minute_df.loc[in_gap, "T07_normal"].any()
    np.testing.assert_allclose(minute_df.loc[~in_gap, "T07_power"], 800.0)
    np.testing.assert_allclose(minute_df["T03_power"], 800.0)
    assert minute_df["T03_normal"].all()


def test_allowing_missing_days_changes_nothing_when_no_day_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lenient load must give the strict load's minutes when the data is complete."""
    start = pd.Timestamp("2026-02-28 22:00", tz="UTC")
    end_excl = pd.Timestamp("2026-03-01 02:00", tz="UTC")
    (tmp_path / "FL" / "HOT" / "2304512" / "2026-02-28").mkdir(parents=True)
    _two_day_loader(monkeypatch, start_dt=start, gap_wtg=None)

    strict, lenient = (
        minute_df_for_period(
            ["T03"],
            free_stream_wtg="T03",
            start_dt=start,
            end_dt_excl=end_excl,
            fastlog_dirs=[tmp_path],
            allow_missing_days=allow_missing_days,
        )
        for allow_missing_days in (False, True)
    )

    pd.testing.assert_frame_equal(strict, lenient)


def test_a_turbine_with_no_folder_and_no_data_is_left_empty_when_missing_days_are_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no folder for the start day the lenient load must still return the other turbine's minutes."""
    start = pd.Timestamp("2026-02-28 22:00", tz="UTC")
    end_excl = start + pd.Timedelta(hours=1)
    (tmp_path / "FL" / "HOT" / "2304512" / "2026-02-28").mkdir(parents=True)

    def fake_load(
        *, wtg_numbers: list[int], start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object
    ) -> pd.DataFrame:
        if wtg_numbers == [7]:
            return pd.DataFrame()
        n_minutes = int((end_dt_excl - start_dt) / pd.Timedelta(minutes=1))
        fl_df = one_hz_fl_df(wtgs=["T03"], start=start_dt, n_minutes=n_minutes)
        return fl_df.loc[(fl_df.index >= start_dt) & (fl_df.index < end_dt_excl)]

    monkeypatch.setattr(minute_data, "load_hot_fl_data", fake_load)

    with pytest.raises(FileNotFoundError, match="no fastlog for T07"):
        minute_df_for_period(
            ["T03", "T07"], free_stream_wtg="T03", start_dt=start, end_dt_excl=end_excl, fastlog_dirs=[tmp_path]
        )

    minute_df = minute_df_for_period(
        ["T03", "T07"],
        free_stream_wtg="T03",
        start_dt=start,
        end_dt_excl=end_excl,
        fastlog_dirs=[tmp_path],
        allow_missing_days=True,
    )

    assert minute_df["T07_power"].isna().all()
    np.testing.assert_allclose(minute_df["T03_power"], 800.0)


def test_days_without_power_lists_each_turbine_and_day() -> None:
    """A turbine absent from the frame is missing on every day; a present one only on its empty days."""
    start = pd.Timestamp("2026-02-20 00:00", tz="UTC")
    fl_df = one_hz_fl_df(wtgs=["T03"], start=start, n_minutes=60)
    end_excl = start + pd.Timedelta(days=2)

    missing = days_without_power(fl_df, wtgs=["T03", "T07"], start_dt=start, end_dt_excl=end_excl)

    assert missing == [("T03", start + pd.Timedelta(days=1)), ("T07", start), ("T07", start + pd.Timedelta(days=1))]


def test_minute_df_for_period_reads_the_configured_filestore_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without ``fastlog_dirs`` the public datapack's filestore is used, as ``training_truth`` does."""
    start = pd.Timestamp("2026-02-20 03:00", tz="UTC")
    (tmp_path / "FL" / "HOT" / "2304512" / "2026-02-20").mkdir(parents=True)
    monkeypatch.setattr(minute_data, "get_filestore_dir", lambda: tmp_path)
    seen = []

    def fake_load(*, data_dir: Path, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
        seen.append(data_dir)
        n_minutes = int((end_dt_excl - start_dt) / pd.Timedelta(minutes=1))
        fl_df = one_hz_fl_df(wtgs=["T03"], start=start_dt, n_minutes=n_minutes)
        return fl_df.loc[(fl_df.index >= start_dt) & (fl_df.index < end_dt_excl)]

    monkeypatch.setattr(minute_data, "load_hot_fl_data", fake_load)

    minute_df = minute_df_for_period(
        ["T03"], free_stream_wtg="T03", start_dt=start, end_dt_excl=start + pd.Timedelta(minutes=5)
    )

    assert seen == [tmp_path]
    assert len(minute_df) == 5


def _write_power_day(filestore: Path, *, serial: str, day: pd.Timestamp) -> None:
    """Write one day of raw 1 Hz power and wind speed files, as the datapack holds them."""
    day_dir = filestore / "FL" / "HOT" / serial / f"{day:%Y-%m-%d}"
    day_dir.mkdir(parents=True)
    index = pd.date_range(day.tz_localize(None), periods=24 * 3600, freq="1s", name="TimeStamp")
    for tag, value in ((POWER_COL, 800.0), (WS_COL, 8.0)):
        pd.DataFrame({f"Wtc_TDI_{tag}": value}, index=index).to_parquet(
            day_dir / f"FL{serial}_Wtc_TDI_{tag}_{day:%Y_%m_%d}.prq"
        )


def test_lenient_load_through_the_real_loader_with_an_empty_turbine_and_a_later_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is faked below the period loader, so the real empty-load path is covered.

    A turbine with no files at all must come back empty, and a turbine whose start day is missing must still be
    read from the folder that holds its later day.
    """
    monkeypatch.setenv("HOT_OPEN_CACHE_DIR", str(tmp_path / "cache"))
    first, second = tmp_path / "first", tmp_path / "second"
    (first / "FL" / "HOT").mkdir(parents=True)
    start = pd.Timestamp("2026-03-01", tz="UTC")
    second_day = start + pd.Timedelta(days=1)
    _write_power_day(second, serial="2304512", day=second_day)

    minute_df = minute_df_for_period(
        ["T03", "T07"],
        free_stream_wtg="T03",
        start_dt=start,
        end_dt_excl=start + pd.Timedelta(days=2),
        fastlog_dirs=[first, second],
        allow_missing_days=True,
    )

    on_second_day = minute_df.index >= second_day
    assert minute_df["T07_power"].isna().all()
    assert minute_df.loc[~on_second_day, "T03_power"].isna().all()
    np.testing.assert_allclose(minute_df.loc[on_second_day, "T03_power"], 800.0)


def test_load_hot_fl_data_returns_an_empty_frame_for_a_turbine_with_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A turbine with no files in the period must give an empty frame, not an error from naming its columns."""
    monkeypatch.setenv("HOT_OPEN_CACHE_DIR", str(tmp_path / "cache"))
    (tmp_path / "FL" / "HOT").mkdir(parents=True)
    start = pd.Timestamp("2026-03-01", tz="UTC")

    fl_df = minute_data.load_hot_fl_data(
        data_dir=tmp_path, wtg_numbers=[7], start_dt=start, end_dt_excl=start + pd.Timedelta(days=1), tags=[POWER_COL]
    )

    assert fl_df.empty


def test_concat_turbines_keeps_every_second_when_one_turbine_stops_early() -> None:
    """Under pandas 2 a plain concat of two regular microsecond indexes of different lengths drops most rows."""

    def one_turbine(wtg: str, seconds: int) -> pd.DataFrame:
        index = pd.date_range("2026-02-11", periods=seconds, freq="1s", tz="UTC", unit="us", name="timestamp")
        return pd.DataFrame({(wtg, "ActPower_Value"): 1.0}, index=index)

    actual = minute_data.concat_turbines([one_turbine("T11", 5_000), one_turbine("T14", 7_000)])

    assert len(actual) == 7_000
    assert actual[("T11", "ActPower_Value")].notna().sum() == 5_000
    assert actual[("T14", "ActPower_Value")].notna().all()


def test_minute_df_for_period_is_the_same_whatever_extra_tags_are_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Extra tags must not change the forward-filling, so nor the minute values or the normal-operation flag."""
    monkeypatch.setenv("HOT_OPEN_CACHE_DIR", str(tmp_path / "cache"))
    extra_tags = [TOGGLE_COL, "GenState_GenState", "MainSRpm_Value"]
    write_filestore_with_a_logging_pause(tmp_path / "Filestore", wtg="T03", day="2026-01-05", extra_tags=extra_tags)

    def minute_df(tags: list[str]) -> pd.DataFrame:
        return minute_df_for_period(
            ["T03"],
            free_stream_wtg="T03",
            start_dt=pd.Timestamp("2026-01-05 00:00", tz="UTC"),
            end_dt_excl=pd.Timestamp("2026-01-05 02:00", tz="UTC"),
            fastlog_dirs=[tmp_path / "Filestore"],
            extra_tags=tags,
        )

    plain, with_extra_tags = minute_df([]), minute_df(extra_tags)

    assert plain["T03_normal"].sum() > 0
    assert not plain["T03_normal"].all()
    pd.testing.assert_frame_equal(with_extra_tags[plain.columns], plain)
