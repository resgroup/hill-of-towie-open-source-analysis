from pathlib import Path

import pandas as pd
import pytest

from hot_open.parquet_io import read_parquet
from hot_open.wake_model_challenge import minute_data
from hot_open.wake_model_challenge import truth as truth_module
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
from hot_open.wake_model_challenge.zxtm import (
    HUB_HEIGHT_M,
    LOS_RANGE_M,
    SEGMENT_LEVELS,
    NoZxtmDataError,
    read_zxtm_minute_means,
)
from scripts.wake_model_challenge_2026 import make_kaggle_data
from scripts.wake_model_challenge_2026.make_kaggle_data import (
    SAMPLE_SUBMISSION_FILE,
    TEST_FILE,
    TEST_MARGIN,
    TEST_ZX300_FILE,
    TEST_ZXTM_FILE,
    ten_minute_df,
    train_minute_df,
    write_table,
    write_test_files,
    zxtm_minute_means_for_period,
)
from tests.synthetic_fastlog import PAD, one_hz_fl_df

START = pd.Timestamp("2026-02-20 01:00", tz="UTC")
N_MINUTES = 12
END_EXCL = START + pd.Timedelta(minutes=N_MINUTES)


def _fake_load(wtgs: list[str], *, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
    return one_hz_fl_df(wtgs=wtgs, start=start_dt, n_minutes=int((end_dt_excl - start_dt) / pd.Timedelta(minutes=1)))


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

    train = train_minute_df(pair, start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path], los_minutes=los)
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

    train = train_minute_df(PAIRS_BY_NAME["T07->T08"], start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path])

    assert UPSTREAM_POWER_COL in train.columns
    assert not [col for col in train.columns if col.startswith("downstream_")]
    assert train["pair"].eq("T07->T08").all()


def test_ten_minute_table_adds_means_of_the_minute_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """The T07 -> T08 table must carry TI and yaw misalignment, empty where a minute of the block is."""
    pair = PAIRS_BY_NAME["T07->T08"]
    index = pd.date_range(START, periods=20, freq="1min", name="timestamp_utc")
    minute_df = pd.DataFrame(
        {
            "upstream_consensus_wind_direction_deg": 270.0,
            "upstream_nacelle_wind_speed_ms": 8.0,
            "upstream_nacelle_ti": 0.1,
            "upstream_power_kW": 800.0,
            "upstream_yaw_misalignment_deg": [-10.0] * 10 + [float("nan")] + [2.0] * 9,
            "upstream_scored": True,
        },
        index=index,
    )
    scada = pd.DataFrame({("T08", "wtc_ActPower_mean"): [500.0, 600.0]}, index=index[::10])
    monkeypatch.setattr(truth_module, "load_hot_10min_data", lambda **_: scada)
    monkeypatch.setattr(truth_module, "get_data_dir", Path)

    ten_min = ten_minute_df(pair, minute_df=minute_df)

    assert ten_min["downstream_power_kW"].tolist() == [500.0, 600.0]
    assert ten_min["upstream_nacelle_ti"].tolist() == pytest.approx([0.1, 0.1])
    assert ten_min["upstream_yaw_misalignment_deg"].iloc[0] == -10.0
    assert pd.isna(ten_min["upstream_yaw_misalignment_deg"].iloc[1])


def test_write_table_names_the_index_and_uses_one_time_unit(tmp_path: Path) -> None:
    """Every Kaggle table must read back indexed by ``timestamp_utc`` at the same resolution."""
    index = pd.date_range(START, periods=3, freq="1min", name="timestamp").as_unit("ns")
    df = pd.DataFrame({"x": 1.0, "period_start": pd.Series(START, index=index).dt.as_unit("s")}, index=index)

    write_table(df, tmp_path / "t.parquet")

    read_back = read_parquet(tmp_path / "t.parquet")
    assert read_back.index.name == "timestamp_utc"
    assert str(read_back.index.dtype) == "datetime64[us, UTC]"
    assert str(read_back["period_start"].dtype) == "datetime64[us, UTC]"


def _fake_zxtm(*, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
    los = pd.DataFrame(
        {(LOS_RANGE_M, HUB_HEIGHT_M, "Left"): 7.0, (LOS_RANGE_M, HUB_HEIGHT_M, "Right"): 6.0},
        index=pd.date_range(start_dt, end_dt_excl, freq="1min", inclusive="left"),
    )
    los.columns = los.columns.set_names(SEGMENT_LEVELS)
    return los


def _fake_zx300(*, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
    index = pd.date_range(start_dt, end_dt_excl, freq="10min", inclusive="left", name="timestamp")
    return pd.DataFrame({"Horizontal Wind Speed (m/s) at 58m": 8.0, "GPS": "57.5 -3.1"}, index=index)


def test_lidar_test_tables_cover_the_periods_each_lidar_is_released_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ZXTM table must hold T07-upstream minutes only, never T03 -> T07's, and the ZX300 table T11's blocks."""
    monkeypatch.setattr(minute_data, "load_period_fl_df", _fake_load)
    monkeypatch.setattr(make_kaggle_data, "load_zxtm_minute_df", _fake_zxtm)
    monkeypatch.setattr(make_kaggle_data, "load_zx_lidar_10min_data", _fake_zx300)

    write_test_files(out_dir=tmp_path, scoring_fastlog_dir=tmp_path, scoring_lidar_dir=tmp_path)

    test = read_parquet(tmp_path / TEST_FILE)
    upstream = test["pair"].str[:3]
    zxtm = read_zxtm_minute_means(tmp_path / TEST_ZXTM_FILE)
    assert zxtm.index.name == "timestamp_utc"
    assert (zxtm.index == test.index[upstream == "T07"]).all()
    assert zxtm[(LOS_RANGE_M, HUB_HEIGHT_M, "Left")].eq(7.0).all()
    zx300 = read_parquet(tmp_path / TEST_ZX300_FILE)
    assert list(zx300.columns) == ["Horizontal Wind Speed (m/s) at 58m"]
    t11_blocks = pd.DatetimeIndex(test.index[upstream == "T11"]).floor("10min").unique()
    assert (zx300.index == t11_blocks).all()


def test_test_files_hold_the_submission_rows_and_a_valid_sample_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The in-period rows of the test table must be the template's rows, and the sample must validate."""
    monkeypatch.setattr(minute_data, "load_period_fl_df", _fake_load)
    monkeypatch.setattr(make_kaggle_data, "load_zxtm_minute_df", _fake_zxtm)
    monkeypatch.setattr(make_kaggle_data, "load_zx_lidar_10min_data", _fake_zx300)

    write_test_files(out_dir=tmp_path, scoring_fastlog_dir=tmp_path, scoring_lidar_dir=tmp_path)

    test = read_parquet(tmp_path / TEST_FILE)
    template = submission_template()
    in_period = test[test[IN_PERIOD_COL]]
    assert (in_period.index == template.index).all()
    assert in_period["pair"].tolist() == template["pair"].tolist()
    n_periods = test["period_start"].nunique()
    assert len(test) == len(template) + 2 * n_periods * int(TEST_MARGIN / pd.Timedelta(minutes=1))
    sample = read_submission(tmp_path / SAMPLE_SUBMISSION_FILE)
    assert sample[DOWNSTREAM_POWER_COL].eq(800.0).all()


def test_a_period_without_zxtm_data_gives_empty_minute_means_and_empty_los_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The power tables must still be built for a period the ZXTM did not measure in."""

    def no_data(**_: object) -> pd.DataFrame:
        raise NoZxtmDataError

    monkeypatch.setattr(make_kaggle_data, "load_zxtm_minute_df", no_data)
    monkeypatch.setattr(minute_data, "load_period_fl_df", _fake_load)

    los = zxtm_minute_means_for_period(start_dt=START, end_dt_excl=END_EXCL)
    train = train_minute_df(
        PAIRS_BY_NAME["T03->T07"], start_dt=START, end_dt_excl=END_EXCL, fastlog_dirs=[tmp_path], los_minutes=los
    )

    assert los.empty
    assert len(train) == N_MINUTES
    assert train[[LEFT_LOS_COL, RIGHT_LOS_COL]].isna().all(axis=None)
