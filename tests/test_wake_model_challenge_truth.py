from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hot_open.wake_model_challenge import minute_data
from hot_open.wake_model_challenge import truth as truth_module
from hot_open.wake_model_challenge.minute_data import (
    POWER_COL,
    POWER_RED_COL,
    TOGGLE_COL,
    WD_COL,
    WS_COL,
    minute_df_for_period,
    pair_minute_df,
    upstream_minute_df,
)
from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_NORMAL_COL,
    DOWNSTREAM_POWER_COL,
    LEFT_LOS_COL,
    PAIR_COL,
    PAIRS_BY_NAME,
    RIGHT_LOS_COL,
    TIMESTAMP_COL,
    TRUTH_COLS,
    UPSTREAM_POWER_COL,
    UPSTREAM_WD_COL,
    UPSTREAM_WS_COL,
    score_training,
    score_training_10min,
    scored_minutes,
)
from hot_open.wake_model_challenge.truth import (
    PUBLIC_DATA_END_EXCL,
    UPSTREAM_SCORED_MINUTES_COL,
    training_truth,
    training_truth_10min,
    training_truth_from_minutes,
)
from hot_open.wake_model_challenge.zxtm import HUB_HEIGHT_M, LOS_RANGE_M, SEGMENT_LEVELS, NoZxtmDataError
from tests.synthetic_fastlog import PAD, one_hz_fl_df

START = pd.Timestamp("2026-02-20 01:00", tz="UTC")
N_MINUTES = 5
END_EXCL = START + pd.Timedelta(minutes=N_MINUTES)


def _patch_loaders(monkeypatch: pytest.MonkeyPatch, *, wtgs: list[str]) -> pd.DataFrame:
    """Replace the fastlog and ZXTM loaders with synthetic data; returns the fastlog frame to edit in place."""
    fl_df = one_hz_fl_df(wtgs=wtgs, start=START, n_minutes=N_MINUTES)
    for wtg in wtgs:
        fl_df[(wtg, POWER_RED_COL)] = 0.0
    minutes = pd.date_range(START - PAD, END_EXCL + PAD, freq="1min", inclusive="left")
    los = pd.DataFrame(
        {(LOS_RANGE_M, HUB_HEIGHT_M, "Left"): 7.0, (LOS_RANGE_M, HUB_HEIGHT_M, "Right"): 6.0}, index=minutes
    )
    los.columns = los.columns.set_names(SEGMENT_LEVELS)
    monkeypatch.setattr(minute_data, "load_period_fl_df", lambda *_, **__: fl_df)
    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", lambda **_: los)
    return fl_df


def test_training_truth_is_in_the_scorer_format(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The frame must have the scorer's columns and minute index so ``score_training`` takes it as it is."""
    pair = PAIRS_BY_NAME["T03->T07"]
    fl_df = _patch_loaders(monkeypatch, wtgs=["T03", "T07"])
    fl_df.loc[START + pd.Timedelta(minutes=2, seconds=30), ("T07", POWER_RED_COL)] = 1.0

    truth = training_truth(pair, start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path], lidar_dir=tmp_path)

    assert list(truth.columns) == list(TRUTH_COLS)
    assert truth.index.equals(pd.date_range(START, END_EXCL, freq="1min", inclusive="left"))
    assert truth.index.name == TIMESTAMP_COL
    assert (truth[PAIR_COL] == pair.name).all()
    np.testing.assert_allclose(truth[UPSTREAM_WD_COL], 209.0)
    np.testing.assert_allclose(truth[DOWNSTREAM_POWER_COL], 800.0)
    np.testing.assert_allclose(truth[LEFT_LOS_COL], 7.0)
    np.testing.assert_allclose(truth[RIGHT_LOS_COL], 6.0)
    assert truth[DOWNSTREAM_NORMAL_COL].tolist() == [True, True, False, True, True]
    assert scored_minutes(truth)["power"].tolist() == [True, True, False, True, True]

    predictions = truth[[DOWNSTREAM_POWER_COL, LEFT_LOS_COL, RIGHT_LOS_COL]]
    assert score_training(predictions, truth=truth)["power_rmse_T03"] == pytest.approx(0.0)


def test_training_truth_leaves_los_empty_for_a_pair_without_lidar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the LiDAR pair has LOS values; the others must not read the ZXTM at all."""
    _patch_loaders(monkeypatch, wtgs=["T11", "T14"])

    def no_zxtm(**_: Path) -> pd.DataFrame:
        msg = "the ZXTM must not be loaded for a pair without LiDAR"
        raise AssertionError(msg)

    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", no_zxtm)

    truth = training_truth(PAIRS_BY_NAME["T11->T14"], start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path])

    assert truth[[LEFT_LOS_COL, RIGHT_LOS_COL]].isna().all(axis=None)
    assert (truth[PAIR_COL] == "T11->T14").all()


@pytest.mark.parametrize(
    "end_dt_excl",
    [PUBLIC_DATA_END_EXCL + pd.Timedelta(minutes=1), pd.Timestamp("2026-09-01 04:30", tz="UTC")],
)
def test_training_truth_refuses_a_period_after_the_public_datapack(
    end_dt_excl: pd.Timestamp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The public function must never build truth past the datapack, whatever data is on disk."""

    def no_load(*_: object, **__: object) -> pd.DataFrame:
        msg = "no data may be loaded for a refused period"
        raise AssertionError(msg)

    monkeypatch.setattr(minute_data, "load_period_fl_df", no_load)
    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", no_load)

    with pytest.raises(ValueError, match="only built for the public datapack"):
        training_truth(
            PAIRS_BY_NAME["T03->T07"],
            start_dt=end_dt_excl - pd.Timedelta(hours=1),
            end_dt_excl=end_dt_excl,
            fastlog_dirs=[],
        )


def test_training_truth_allows_a_period_ending_with_the_datapack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last minute of the datapack is still training data."""
    _patch_loaders(monkeypatch, wtgs=["T03", "T07"])

    truth = training_truth(
        PAIRS_BY_NAME["T03->T07"],
        start_dt=PUBLIC_DATA_END_EXCL - pd.Timedelta(minutes=3),
        end_dt_excl=PUBLIC_DATA_END_EXCL,
        fastlog_dirs=[tmp_path],
        lidar_dir=tmp_path,
    )

    assert len(truth) == 3


def test_training_truth_returns_a_utc_index_for_times_in_another_zone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scorer's frames are indexed in UTC, so times given in another zone must come back in UTC."""
    _patch_loaders(monkeypatch, wtgs=["T03", "T07"])

    truth = training_truth(
        PAIRS_BY_NAME["T03->T07"],
        start_dt=START.tz_convert("Europe/London"),
        end_dt_excl=END_EXCL.tz_convert("Asia/Tokyo"),
        fastlog_dirs=[tmp_path],
        lidar_dir=tmp_path,
    )

    assert str(pd.DatetimeIndex(truth.index).tz) == "UTC"
    assert truth.index.equals(pd.date_range(START, END_EXCL, freq="1min", inclusive="left"))


def test_training_truth_needs_timezone_aware_times() -> None:
    """A naive time would compare wrongly against the datapack end, so it is rejected."""
    with pytest.raises(ValueError, match="timezone-aware"):
        training_truth(
            PAIRS_BY_NAME["T03->T07"],
            start_dt=pd.Timestamp("2026-02-20 01:00"),
            end_dt_excl=pd.Timestamp("2026-02-20 02:00"),
            fastlog_dirs=[],
        )


def test_training_truth_leaves_los_empty_where_the_zxtm_has_no_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long training period may include days without ZXTM data; they must not stop the power truth."""
    _patch_loaders(monkeypatch, wtgs=["T03", "T07"])

    def no_data(**_: object) -> pd.DataFrame:
        msg = "no ZXTM 5060 fastlog data"
        raise NoZxtmDataError(msg)

    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", no_data)

    truth = training_truth(
        PAIRS_BY_NAME["T03->T07"], start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path], lidar_dir=tmp_path
    )

    assert truth[[LEFT_LOS_COL, RIGHT_LOS_COL]].isna().all(axis=None)
    np.testing.assert_allclose(truth[DOWNSTREAM_POWER_COL], 800.0)


def _patch_ten_minute_loaders(
    monkeypatch: pytest.MonkeyPatch, *, start_dt: pd.Timestamp, n_minutes: int
) -> pd.DataFrame:
    """Synthetic T07 fastlog in the T07 -> T08 window and T08 10-minute SCADA; returns the fastlog to edit."""
    fl_df = one_hz_fl_df(wtgs=["T07"], start=start_dt, n_minutes=n_minutes)
    fl_df[("T07", WD_COL)] = 275.0
    monkeypatch.setattr(minute_data, "load_period_fl_df", lambda *_, **__: fl_df)
    scada_index = pd.date_range(start_dt, periods=n_minutes // 10, freq="10min", name="TimeStamp_StartFormat")
    scada_df = pd.DataFrame(
        {("T08", "wtc_ActPower_mean"): np.arange(len(scada_index)) * 100.0 + 500.0}, index=scada_index
    )
    monkeypatch.setattr(truth_module, "load_hot_10min_data", lambda **_: scada_df)
    return fl_df


def test_training_truth_10min_joins_upstream_minutes_to_downstream_scada(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T08 has no 1 Hz power, so its 10-minute SCADA power sits beside 10-minute means of T07's minutes."""
    start = pd.Timestamp("2026-02-20 01:00", tz="UTC")
    fl_df = _patch_ten_minute_loaders(monkeypatch, start_dt=start, n_minutes=30)
    second_block = (fl_df.index >= start + pd.Timedelta(minutes=10)) & (fl_df.index < start + pd.Timedelta(minutes=13))
    fl_df.loc[second_block, ("T07", POWER_COL)] = 100.0  # three minutes below the upstream power threshold
    gap = (fl_df.index >= start + pd.Timedelta(minutes=25)) & (fl_df.index < start + pd.Timedelta(minutes=26))
    fl_df.loc[gap, ("T07", POWER_COL)] = np.nan  # one minute without power

    truth = training_truth_10min(
        PAIRS_BY_NAME["T07->T08"],
        start_dt=start,
        end_dt_excl=start + pd.Timedelta(minutes=30),
        fastlog_dirs=[tmp_path],
        data_dir=tmp_path,
    )

    assert truth.index.equals(pd.date_range(start, periods=3, freq="10min"))
    assert truth.index.name == TIMESTAMP_COL
    assert (truth[PAIR_COL] == "T07->T08").all()
    assert truth[DOWNSTREAM_POWER_COL].tolist() == [500.0, 600.0, 700.0]
    assert truth[UPSTREAM_SCORED_MINUTES_COL].tolist() == [10, 7, 9]
    assert truth[UPSTREAM_WD_COL].iloc[0] == pytest.approx(275.0)
    assert truth[UPSTREAM_WS_COL].iloc[0] == pytest.approx(8.0)
    assert truth[UPSTREAM_POWER_COL].iloc[:2].tolist() == pytest.approx([800.0, 590.0])
    assert np.isnan(truth[UPSTREAM_POWER_COL].iloc[2])


def test_training_truth_10min_keeps_a_block_missing_only_wind_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scored-minute filter does not use wind speed, so a minute without it must not drop its 10-minute block."""
    start = pd.Timestamp("2026-02-20 01:00", tz="UTC")
    fl_df = _patch_ten_minute_loaders(monkeypatch, start_dt=start, n_minutes=20)
    gap = (fl_df.index >= start + pd.Timedelta(minutes=13)) & (fl_df.index < start + pd.Timedelta(minutes=14))
    fl_df.loc[gap, ("T07", WS_COL)] = np.nan
    pair = PAIRS_BY_NAME["T07->T08"]

    truth = training_truth_10min(
        pair, start_dt=start, end_dt_excl=start + pd.Timedelta(minutes=20), fastlog_dirs=[tmp_path], data_dir=tmp_path
    )
    scores = score_training_10min(truth[[DOWNSTREAM_POWER_COL]], truth_10min=truth)

    assert truth[UPSTREAM_POWER_COL].tolist() == pytest.approx([800.0, 800.0])
    assert truth[UPSTREAM_WD_COL].iloc[1] == pytest.approx(275.0)
    assert np.isnan(truth[UPSTREAM_WS_COL].iloc[1])
    assert scores["power_blocks_10min_T07"] == 2


@pytest.mark.parametrize("table", ["upstream", "period", "period_renamed"])
def test_training_truth_10min_takes_a_minute_table_instead_of_loading_fastlog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, table: str
) -> None:
    """A minute table already loaded must give the same 10-minute truth, so the fastlog is not read twice."""
    pair = PAIRS_BY_NAME["T07->T08"]
    start = pd.Timestamp("2026-02-20 01:00", tz="UTC")
    end_excl = start + pd.Timedelta(minutes=30)
    fl_df = _patch_ten_minute_loaders(monkeypatch, start_dt=start, n_minutes=30)
    second_block = (fl_df.index >= start + pd.Timedelta(minutes=10)) & (fl_df.index < start + pd.Timedelta(minutes=13))
    fl_df.loc[second_block, ("T07", POWER_COL)] = 100.0
    expected = training_truth_10min(
        pair, start_dt=start, end_dt_excl=end_excl, fastlog_dirs=[tmp_path], data_dir=tmp_path
    )
    if table == "upstream":
        minutes = upstream_minute_df(pair, start_dt=start, end_dt_excl=end_excl, fastlog_dirs=[tmp_path])
    else:
        minutes = minute_df_for_period(
            ["T07"], free_stream_wtg="T07", start_dt=start, end_dt_excl=end_excl, fastlog_dirs=[tmp_path]
        )
        if table == "period_renamed":
            minutes = pair_minute_df(minutes, pair=pair)

    def no_fastlog(*_: object, **__: object) -> pd.DataFrame:
        msg = "the fastlog must not be loaded again"
        raise AssertionError(msg)

    monkeypatch.setattr(minute_data, "load_period_fl_df", no_fastlog)

    truth = training_truth_10min(pair, start_dt=start, end_dt_excl=end_excl, data_dir=tmp_path, minute_df=minutes)
    short = training_truth_10min(
        pair, start_dt=start, end_dt_excl=end_excl, data_dir=tmp_path, minute_df=minutes.iloc[:25]
    )

    assert expected[UPSTREAM_SCORED_MINUTES_COL].tolist() == [10, 7, 10]
    pd.testing.assert_frame_equal(truth, expected)
    assert short[UPSTREAM_SCORED_MINUTES_COL].tolist() == [10, 7, 5]
    assert np.isnan(short[UPSTREAM_POWER_COL].iloc[2])
    with pytest.raises(ValueError, match="missing columns"):
        training_truth_10min(
            pair,
            start_dt=start,
            end_dt_excl=end_excl,
            data_dir=tmp_path,
            minute_df=minutes[["upstream_consensus_wind_direction_deg"]],
        )


def test_training_truth_10min_refuses_a_period_after_the_public_datapack() -> None:
    """The 10-minute route has the same limit as the minute one."""
    with pytest.raises(ValueError, match="only built for the public datapack"):
        training_truth_10min(
            PAIRS_BY_NAME["T07->T08"],
            start_dt=pd.Timestamp("2026-10-10 20:00", tz="UTC"),
            end_dt_excl=pd.Timestamp("2026-10-11 00:00", tz="UTC"),
            fastlog_dirs=[],
        )


def test_training_truth_10min_needs_ten_minute_boundaries() -> None:
    """A period that cuts a 10-minute SCADA record would pair it with part of its minutes."""
    with pytest.raises(ValueError, match="10-minute boundaries"):
        training_truth_10min(
            PAIRS_BY_NAME["T07->T08"],
            start_dt=pd.Timestamp("2026-02-20 01:05", tz="UTC"),
            end_dt_excl=pd.Timestamp("2026-02-20 02:00", tz="UTC"),
            fastlog_dirs=[],
        )


def test_training_truth_does_not_hide_a_bad_zxtm_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only missing ZXTM data leaves the LOS empty; a file that fails the loader's checks must still raise."""
    _patch_loaders(monkeypatch, wtgs=["T03", "T07"])

    def bad_file(**_: object) -> pd.DataFrame:
        msg = "something is wrong"
        raise ValueError(msg)

    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", bad_file)

    with pytest.raises(ValueError, match="something is wrong"):
        training_truth(
            PAIRS_BY_NAME["T03->T07"], start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path], lidar_dir=tmp_path
        )


@pytest.mark.parametrize("rename", [True, False])
def test_training_truth_from_minutes_matches_training_truth_without_loading_fastlog_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, rename: bool
) -> None:
    """A minute table loaded once with the toggle must give the same truth, so nobody has to load the fastlog twice."""
    pair = PAIRS_BY_NAME["T03->T07"]
    fl_df = _patch_loaders(monkeypatch, wtgs=["T03", "T07"])
    fl_df[("T03", TOGGLE_COL)] = 1.0
    fl_df.loc[START + pd.Timedelta(minutes=2, seconds=30), ("T07", POWER_RED_COL)] = 1.0
    expected = training_truth(pair, start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path], lidar_dir=tmp_path)
    minutes = minute_df_for_period(
        ["T03", "T07"], free_stream_wtg="T03", start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path]
    )
    if rename:
        minutes = pair_minute_df(minutes, pair=pair)

    def no_fastlog(*_: object, **__: object) -> pd.DataFrame:
        msg = "the fastlog must not be loaded again"
        raise AssertionError(msg)

    monkeypatch.setattr(minute_data, "load_period_fl_df", no_fastlog)

    truth = training_truth_from_minutes(pair, minute_df=minutes, lidar_dir=tmp_path)

    pd.testing.assert_frame_equal(truth, expected)
    reversed_truth = training_truth_from_minutes(pair, minute_df=minutes.iloc[::-1], lidar_dir=tmp_path)
    pd.testing.assert_frame_equal(reversed_truth, expected.iloc[::-1])


def test_training_truth_from_minutes_takes_zxtm_minute_means_instead_of_loading_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ZXTM minute means already loaded must be used as they are, so the LiDAR is not read twice."""
    pair = PAIRS_BY_NAME["T03->T07"]
    _patch_loaders(monkeypatch, wtgs=["T03", "T07"])
    expected = training_truth(pair, start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path], lidar_dir=tmp_path)
    minutes = minute_df_for_period(
        ["T03", "T07"], free_stream_wtg="T03", start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path]
    )
    los = truth_module.load_zxtm_minute_df(start_dt=START, end_dt_excl=END_EXCL)

    def no_zxtm(**_: object) -> pd.DataFrame:
        msg = "the ZXTM must not be loaded again"
        raise AssertionError(msg)

    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", no_zxtm)

    truth = training_truth_from_minutes(pair, minute_df=minutes, los_minutes=los)
    partial = training_truth_from_minutes(
        pair, minute_df=minutes, los_minutes=los.loc[los.index >= START + pd.Timedelta("2min")]
    )

    pd.testing.assert_frame_equal(truth, expected)
    assert partial[LEFT_LOS_COL].isna().tolist() == [True, True, False, False, False]
    assert partial[RIGHT_LOS_COL].dropna().tolist() == [6.0, 6.0, 6.0]


def test_training_truth_from_minutes_refuses_minutes_after_the_public_datapack_and_missing_columns() -> None:
    """The public truth builders must not build truth for scoring days, whatever table they are handed."""
    pair = PAIRS_BY_NAME["T03->T07"]
    late = pd.DataFrame(index=pd.date_range("2026-09-01 02:00", periods=3, freq="1min", tz="UTC"))
    with pytest.raises(ValueError, match="only built for the public datapack"):
        training_truth_from_minutes(pair, minute_df=late)
    unsorted = pd.DataFrame(index=pd.DatetimeIndex([START, late.index[0], START + pd.Timedelta(minutes=1)]))
    with pytest.raises(ValueError, match="only built for the public datapack"):
        training_truth_from_minutes(pair, minute_df=unsorted)
    upstream_only = pd.DataFrame(
        {"upstream_consensus_wind_direction_deg": 209.0, "upstream_nacelle_wind_speed_ms": 8.0},
        index=pd.date_range(START, periods=3, freq="1min"),
    )
    with pytest.raises(ValueError, match="missing columns"):
        training_truth_from_minutes(pair, minute_df=upstream_only)
    with pytest.raises(ValueError, match="no rows"):
        training_truth_from_minutes(pair, minute_df=upstream_only.iloc[:0])
