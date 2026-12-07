from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("floris")

from hot_open.wake_model_challenge import minute_data
from hot_open.wake_model_challenge import truth as truth_module
from hot_open.wake_model_challenge.minute_data import POWER_COL, WD_COL, YAW_POS_COL
from hot_open.wake_model_challenge.scoring import PAIRS_BY_NAME
from hot_open.wake_model_challenge.zxtm import HUB_HEIGHT_M, LOS_RANGE_M, SEGMENT_LEVELS, write_zxtm_minute_means
from scripts.wake_model_challenge_2026.baseline_training_scores import (
    COPY_UPSTREAM,
    FLORIS_EXAMPLE,
    baseline_training_scores,
    baseline_training_scores_10min,
    markdown_table,
    markdown_table_10min,
)
from scripts.wake_model_challenge_2026.make_kaggle_data import (
    ZXTM_FILE,
    ten_minute_df,
    train_10min_file,
    train_file,
    train_minute_df,
    write_table,
)
from tests.synthetic_fastlog import PAD, one_hz_fl_df

START = pd.Timestamp("2026-02-20 01:00", tz="UTC")
N_MINUTES = 12
END_EXCL = START + pd.Timedelta(minutes=N_MINUTES)
# from the Zenodo turbine metadata
METADATA = pd.DataFrame(
    {"Name": ["T03", "T07"], "Latitude": [57.50206973, 57.50513302], "Longitude": [-3.088980479, -3.085850762]}
)


def test_baselines_are_scored_on_the_same_minutes_of_a_training_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both baselines must come out with a power and an L-R term on the same scored minutes and blocks.

    T07 makes 600 kW behind T03's 800 kW except in two minutes that are not scored, so copying T03 is out by
    200 / 800 on every scored minute; its two beams are equal, so its L-R error is the measured L-R.
    """
    monkeypatch.setenv("HOT_OPEN_FILESTORE_DIR", str(tmp_path))
    fl_df = one_hz_fl_df(wtgs=["T03", "T07"], start=START, n_minutes=N_MINUTES)
    fl_df[("T07", POWER_COL)] = 600.0
    out_of_window = (fl_df.index >= START + pd.Timedelta(minutes=10)) & (fl_df.index < END_EXCL)
    fl_df.loc[out_of_window, ("T03", WD_COL)] = 230.0
    los = pd.DataFrame(
        {(LOS_RANGE_M, HUB_HEIGHT_M, "Left"): 7.0, (LOS_RANGE_M, HUB_HEIGHT_M, "Right"): 6.0},
        index=pd.date_range(START - PAD, END_EXCL + PAD, freq="1min", inclusive="left"),
    )
    los.columns = los.columns.set_names(SEGMENT_LEVELS)
    monkeypatch.setattr(minute_data, "load_period_fl_df", lambda *_, **__: fl_df)
    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", lambda **_: los)

    scores = baseline_training_scores(
        metadata_df=METADATA, start_dt=START, end_dt_excl=END_EXCL, pair_names=("T03->T07",)
    )

    assert scores["baseline"].tolist() == [COPY_UPSTREAM, FLORIS_EXAMPLE]
    assert scores["power_minutes"].tolist() == [10, 10]
    assert scores["lidar_blocks"].tolist() == [1, 1]
    copy, floris = scores.iloc[0], scores.iloc[1]
    assert copy["power_rmse"] == pytest.approx(0.25)
    assert copy["lr_rmse_pct_points"] == pytest.approx(100 * 1.0 / 6.5)
    assert 0 < floris["power_rmse"] < 1
    assert floris["lr_rmse_pct_points"] > 0
    table = markdown_table(scores).splitlines()
    assert table[2] == "| T03 → T07 | copy upstream | 0.250 | 10 | 15.4 pp | 1 |"


def test_baselines_score_the_same_from_the_kaggle_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``kaggle_dir`` the scores must be those of the 1 Hz route, without loading any fastlog."""
    monkeypatch.setenv("HOT_OPEN_FILESTORE_DIR", str(tmp_path))
    fl_df = one_hz_fl_df(wtgs=["T03", "T07"], start=START, n_minutes=N_MINUTES)
    fl_df[("T07", POWER_COL)] = 600.0
    los = pd.DataFrame(
        {(LOS_RANGE_M, HUB_HEIGHT_M, "Left"): 7.0, (LOS_RANGE_M, HUB_HEIGHT_M, "Right"): 6.0},
        index=pd.date_range(START - PAD, END_EXCL + PAD, freq="1min", inclusive="left"),
    )
    los.columns = los.columns.set_names(SEGMENT_LEVELS)
    monkeypatch.setattr(minute_data, "load_period_fl_df", lambda *_, **__: fl_df)
    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", lambda **_: los)
    names = ("T03->T07",)
    expected = baseline_training_scores(metadata_df=METADATA, start_dt=START, end_dt_excl=END_EXCL, pair_names=names)
    pair = PAIRS_BY_NAME["T03->T07"]
    write_table(
        train_minute_df(pair, start_dt=START, end_dt_excl=END_EXCL, los_minutes=los), tmp_path / train_file(pair)
    )
    write_zxtm_minute_means(los, tmp_path / ZXTM_FILE)

    def no_fastlog(*_: object, **__: object) -> pd.DataFrame:
        msg = "the Kaggle route must not load fastlog"
        raise AssertionError(msg)

    monkeypatch.setattr(minute_data, "load_period_fl_df", no_fastlog)
    monkeypatch.setattr(truth_module, "load_zxtm_minute_df", no_fastlog)

    scores = baseline_training_scores(
        metadata_df=METADATA, start_dt=START, end_dt_excl=END_EXCL, pair_names=names, kaggle_dir=tmp_path
    )

    pd.testing.assert_frame_equal(scores, expected)


def test_markdown_table_leaves_the_lr_cells_empty_for_a_pair_without_lidar() -> None:
    """Only T03 -> T07 has an L-R term; the other pairs' rows must not print a NaN."""
    scores = pd.DataFrame(
        {
            "pair": ["T11->T14"],
            "baseline": [COPY_UPSTREAM],
            "power_rmse": [0.41234],
            "power_minutes": [10451],
            "lr_rmse_pct_points": [None],
            "lidar_blocks": [None],
        }
    )

    assert markdown_table(scores).splitlines()[2] == "| T11 → T14 | copy upstream | 0.412 | 10,451 | - | - |"


def test_ten_minute_baselines_score_the_same_from_the_datapack_and_the_kaggle_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T07 -> T08 must get both baselines on the 10-minute check, and the same from either source.

    T07 makes 800 kW and T08 500, 600 and 700 kW in three scored blocks, so copying T07 is out by 300, 200 and
    100 over 800.
    """
    monkeypatch.setenv("HOT_OPEN_FILESTORE_DIR", str(tmp_path))
    pair = PAIRS_BY_NAME["T07->T08"]
    end_excl = START + pd.Timedelta(minutes=30)
    metadata = pd.DataFrame(
        {"Name": ["T07", "T08"], "Latitude": [57.50513302, 57.50465629], "Longitude": [-3.085850762, -3.077542275]}
    )
    fl_df = one_hz_fl_df(wtgs=["T07"], start=START, n_minutes=30)
    fl_df[("T07", WD_COL)] = 275.0
    fl_df[("T07", YAW_POS_COL)] = 275.0
    scada_df = pd.DataFrame(
        {("T08", "wtc_ActPower_mean"): [500.0, 600.0, 700.0]},
        index=pd.date_range(START, periods=3, freq="10min", name="TimeStamp_StartFormat"),
    )
    monkeypatch.setattr(minute_data, "load_period_fl_df", lambda *_, **__: fl_df)
    monkeypatch.setattr(truth_module, "load_hot_10min_data", lambda **_: scada_df)

    scores = baseline_training_scores_10min(metadata_df=metadata, start_dt=START, end_dt_excl=end_excl)

    assert scores["baseline"].tolist() == [COPY_UPSTREAM, FLORIS_EXAMPLE]
    assert scores["power_blocks_10min"].tolist() == [3, 3]
    assert scores["power_rmse_10min"].iloc[0] == pytest.approx(((0.375**2 + 0.25**2 + 0.125**2) / 3) ** 0.5)
    assert 0 < scores["power_rmse_10min"].iloc[1] < 1
    assert markdown_table_10min(scores).splitlines()[2] == "| T07 → T08 | copy upstream | 0.270 | 3 |"

    minute_df = train_minute_df(pair, start_dt=START, end_dt_excl=end_excl)
    write_table(minute_df, tmp_path / train_file(pair))
    write_table(ten_minute_df(pair, minute_df=minute_df), tmp_path / train_10min_file(pair))

    def no_load(*_: object, **__: object) -> pd.DataFrame:
        msg = "the Kaggle route must not load fastlog or SCADA"
        raise AssertionError(msg)

    monkeypatch.setattr(minute_data, "load_period_fl_df", no_load)
    monkeypatch.setattr(truth_module, "load_hot_10min_data", no_load)

    from_kaggle = baseline_training_scores_10min(
        metadata_df=metadata, start_dt=START, end_dt_excl=end_excl, kaggle_dir=tmp_path
    )

    pd.testing.assert_frame_equal(from_kaggle, scores)
