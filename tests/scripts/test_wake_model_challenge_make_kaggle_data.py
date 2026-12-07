from pathlib import Path

import pandas as pd
import pytest

from hot_open.parquet_io import read_parquet
from hot_open.wake_model_challenge import minute_data
from hot_open.wake_model_challenge.minute_data import IN_PERIOD_COL, POWER_COL
from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_POWER_COL,
    LEFT_LOS_COL,
    PAIRS_BY_NAME,
    RIGHT_LOS_COL,
    UPSTREAM_POWER_COL,
    read_submission,
    score_training,
    submission_template,
)
from hot_open.wake_model_challenge.truth import training_truth_from_minutes
from hot_open.wake_model_challenge.zxtm import HUB_HEIGHT_M, LOS_RANGE_M, SEGMENT_LEVELS
from scripts.wake_model_challenge_2026.make_kaggle_data import (
    SAMPLE_SUBMISSION_FILE,
    TEST_FILE,
    TEST_MARGIN,
    train_minute_df,
    write_test_files,
)
from tests.synthetic_fastlog import PAD, one_hz_fl_df

START = pd.Timestamp("2026-02-20 01:00", tz="UTC")
N_MINUTES = 12
END_EXCL = START + pd.Timedelta(minutes=N_MINUTES)


def _fake_load(wtgs: list[str], *, start: pd.Timestamp, end_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
    return one_hz_fl_df(wtgs=wtgs, start=start, n_minutes=int((end_excl - start) / pd.Timedelta(minutes=1)))


def test_train_table_scores_as_the_challenge_does_after_a_parquet_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A participant must be able to score a model from the training file alone, LOS columns included."""

    def fake_load(wtgs: list[str], **kwargs: object) -> pd.DataFrame:
        fl_df = _fake_load(wtgs, **kwargs)  # type: ignore[arg-type]
        fl_df[("T07", POWER_COL)] = 600.0
        return fl_df

    monkeypatch.setattr(minute_data, "load_period_fl_df", fake_load)
    los = pd.DataFrame(
        {(LOS_RANGE_M, HUB_HEIGHT_M, "Left"): 7.0, (LOS_RANGE_M, HUB_HEIGHT_M, "Right"): 6.0},
        index=pd.date_range(START - PAD, END_EXCL + PAD, freq="1min", inclusive="left"),
    )
    los.columns = los.columns.set_names(SEGMENT_LEVELS)
    pair = PAIRS_BY_NAME["T03->T07"]

    train = train_minute_df(pair, start=START, end_excl=END_EXCL, fastlog_dirs=[tmp_path], los_minutes=los)
    train.to_parquet(tmp_path / "train.parquet")
    train = read_parquet(tmp_path / "train.parquet")

    assert len(train) == N_MINUTES
    assert train[LEFT_LOS_COL].eq(7.0).all()
    assert train[RIGHT_LOS_COL].eq(6.0).all()
    assert {"upstream_toggle_on", "upstream_toggle_off", "upstream_scored", DOWNSTREAM_POWER_COL} <= set(train.columns)
    truth = training_truth_from_minutes(pair, minute_df=train, los_minutes=los)
    predictions = truth[[DOWNSTREAM_POWER_COL, LEFT_LOS_COL, RIGHT_LOS_COL]].copy()
    predictions[DOWNSTREAM_POWER_COL] = truth[UPSTREAM_POWER_COL]
    terms = score_training(predictions, truth=truth)
    assert terms["power_minutes_T03"] == N_MINUTES
    assert terms["power_rmse_T03"] == pytest.approx(0.25)
    assert terms["lr_rmse_pct_points"] == pytest.approx(0.0)


def test_train_table_has_no_downstream_columns_for_a_turbine_without_fastlog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T08 has no 1 Hz data in the datapack, so its table must be built from T07 alone."""
    monkeypatch.setattr(minute_data, "load_period_fl_df", _fake_load)

    train = train_minute_df(PAIRS_BY_NAME["T07->T08"], start=START, end_excl=END_EXCL, fastlog_dirs=[tmp_path])

    assert UPSTREAM_POWER_COL in train.columns
    assert not [col for col in train.columns if col.startswith("downstream_")]
    assert train["pair"].eq("T07->T08").all()


def test_test_files_hold_the_submission_rows_and_a_valid_sample_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The in-period rows of the test table must be the template's rows, and the sample must validate."""
    monkeypatch.setattr(minute_data, "load_period_fl_df", _fake_load)

    write_test_files(out_dir=tmp_path, scoring_fastlog_dir=tmp_path)

    test = read_parquet(tmp_path / TEST_FILE)
    template = submission_template()
    in_period = test[test[IN_PERIOD_COL]]
    pd.testing.assert_index_equal(in_period.index, template.index, check_names=False)
    assert in_period["pair"].tolist() == template["pair"].tolist()
    n_periods = test["period_start"].nunique()
    assert len(test) == len(template) + 2 * n_periods * int(TEST_MARGIN / pd.Timedelta(minutes=1))
    sample = read_submission(tmp_path / SAMPLE_SUBMISSION_FILE)
    assert sample[DOWNSTREAM_POWER_COL].eq(800.0).all()
