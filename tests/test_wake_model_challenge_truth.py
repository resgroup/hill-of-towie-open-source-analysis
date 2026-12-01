from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hot_open.wake_model_challenge import truth as truth_module
from hot_open.wake_model_challenge.minute_data import POWER_RED_COL
from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_NORMAL_COL,
    DOWNSTREAM_POWER_COL,
    LEFT_LOS_COL,
    PAIR_COL,
    PAIRS_BY_NAME,
    RIGHT_LOS_COL,
    TIMESTAMP_COL,
    TRUTH_COLS,
    UPSTREAM_WD_COL,
    score_training,
    scored_minutes,
)
from hot_open.wake_model_challenge.truth import PUBLIC_DATA_END_EXCL, training_truth
from hot_open.wake_model_challenge.zxtm import HUB_HEIGHT_M, LOS_RANGE_M, SEGMENT_LEVELS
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
    monkeypatch.setattr(truth_module, "load_period_fl_df", lambda *_, **__: fl_df)
    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", lambda **_: los)
    return fl_df


def test_training_truth_is_in_the_scorer_format(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The frame must have the scorer's columns and minute index so ``score_training`` takes it as it is."""
    pair = PAIRS_BY_NAME["T03->T07"]
    fl_df = _patch_loaders(monkeypatch, wtgs=["T03", "T07"])
    fl_df.loc[START + pd.Timedelta(minutes=2, seconds=30), ("T07", POWER_RED_COL)] = 1.0

    truth = training_truth(pair, start=START, end_excl=END_EXCL, fastlog_dirs=[tmp_path], lidar_dir=tmp_path)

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
    assert score_training(predictions, truth)["power_rmse_T03"] == pytest.approx(0.0)


def test_training_truth_leaves_los_empty_for_a_pair_without_lidar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the LiDAR pair has LOS values; the others must not read the ZXTM at all."""
    _patch_loaders(monkeypatch, wtgs=["T11", "T14"])

    def no_zxtm(**_: Path) -> pd.DataFrame:
        msg = "the ZXTM must not be loaded for a pair without LiDAR"
        raise AssertionError(msg)

    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", no_zxtm)

    truth = training_truth(PAIRS_BY_NAME["T11->T14"], start=START, end_excl=END_EXCL, fastlog_dirs=[tmp_path])

    assert truth[[LEFT_LOS_COL, RIGHT_LOS_COL]].isna().all(axis=None)
    assert (truth[PAIR_COL] == "T11->T14").all()


@pytest.mark.parametrize(
    "end_excl",
    [PUBLIC_DATA_END_EXCL + pd.Timedelta(minutes=1), pd.Timestamp("2026-09-01 04:30", tz="UTC")],
)
def test_training_truth_refuses_a_period_after_the_public_datapack(
    end_excl: pd.Timestamp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The public function must never build truth past the datapack, whatever data is on disk."""

    def no_load(*_: object, **__: object) -> pd.DataFrame:
        msg = "no data may be loaded for a refused period"
        raise AssertionError(msg)

    monkeypatch.setattr(truth_module, "load_period_fl_df", no_load)
    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", no_load)

    with pytest.raises(ValueError, match="only built for the public datapack"):
        training_truth(
            PAIRS_BY_NAME["T03->T07"], start=end_excl - pd.Timedelta(hours=1), end_excl=end_excl, fastlog_dirs=[]
        )


def test_training_truth_allows_a_period_ending_with_the_datapack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last minute of the datapack is still training data."""
    _patch_loaders(monkeypatch, wtgs=["T03", "T07"])

    truth = training_truth(
        PAIRS_BY_NAME["T03->T07"],
        start=PUBLIC_DATA_END_EXCL - pd.Timedelta(minutes=3),
        end_excl=PUBLIC_DATA_END_EXCL,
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
        start=START.tz_convert("Europe/London"),
        end_excl=END_EXCL.tz_convert("Asia/Tokyo"),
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
            start=pd.Timestamp("2026-02-20 01:00"),
            end_excl=pd.Timestamp("2026-02-20 02:00"),
            fastlog_dirs=[],
        )
