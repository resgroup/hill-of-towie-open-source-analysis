from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hot_open.wake_model_challenge import minute_data
from hot_open.wake_model_challenge.minute_data import POWER_COL, POWER_RED_COL, WS_COL, scoring_minute_df
from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_POWER_COL,
    LEFT_LOS_COL,
    RIGHT_LOS_COL,
    SCORING_PERIODS,
    read_submission,
    write_submission,
)
from scripts.wake_model_challenge_2026.copy_upstream_submission import copy_upstream_submission
from tests.synthetic_fastlog import one_hz_fl_df


def test_copy_upstream_submission_is_valid_and_copies_power_and_wind_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The package-only example must give a file the validator takes, even with a gap in the upstream data."""
    gap_start = SCORING_PERIODS[0][0]

    def fake_load(wtgs: list[str], *, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, **_: object) -> pd.DataFrame:
        fl_df = one_hz_fl_df(
            wtgs=wtgs, start=start_dt, n_minutes=int((end_dt_excl - start_dt) / pd.Timedelta(minutes=1))
        )
        fl_df[(wtgs[0], POWER_RED_COL)] = 0.0
        in_gap = (fl_df.index >= gap_start) & (fl_df.index < gap_start + pd.Timedelta(minutes=1))
        fl_df.loc[in_gap, [(wtgs[0], POWER_COL), (wtgs[0], WS_COL)]] = np.nan
        return fl_df

    monkeypatch.setattr(minute_data, "load_period_fl_df", fake_load)
    minutes = scoring_minute_df(fastlog_dirs=[tmp_path])

    submission = copy_upstream_submission(minutes)
    write_submission(submission, tmp_path / "submission.csv")

    read_back = read_submission(tmp_path / "submission.csv")
    filled = minutes.index != gap_start
    np.testing.assert_allclose(read_back.loc[filled, DOWNSTREAM_POWER_COL], minutes.loc[filled, "upstream_power_kW"])
    assert read_back.loc[gap_start, DOWNSTREAM_POWER_COL] == 0.0
    lidar_rows = read_back[LEFT_LOS_COL].notna()
    assert lidar_rows.any()
    pd.testing.assert_series_equal(
        read_back.loc[lidar_rows, LEFT_LOS_COL], read_back.loc[lidar_rows, RIGHT_LOS_COL], check_names=False
    )
