"""Measured values in the scorer's format for the Hill of Towie wake steering challenge.

``training_truth`` builds, for any pair and any period in the public datapack, the frame that the scorer compares
predictions against: the pair, the upstream turbine's consensus wind direction, nacelle wind speed and power, both
turbines' normal-operation flags, the downstream turbine's power and, for the LiDAR pair, the ZXTM Left and Right
LOS minute means at ``LOS_RANGE_M`` and hub height. ``scoring.score_training`` scores predictions against it.
"""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from hot_open.settings import get_filestore_dir
from hot_open.wake_model_challenge.minute_data import load_period_fl_df, make_minute_df, normal_minutes
from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_NORMAL_COL,
    DOWNSTREAM_POWER_COL,
    LEFT_LOS_COL,
    PAIR_COL,
    RIGHT_LOS_COL,
    TIMESTAMP_COL,
    TRUTH_COLS,
    UPSTREAM_NORMAL_COL,
    UPSTREAM_POWER_COL,
    UPSTREAM_WD_COL,
    UPSTREAM_WS_COL,
    TurbinePair,
)
from hot_open.wake_model_challenge.zxtm import HUB_HEIGHT_M, LOS_RANGE_M, load_zxtm_minute_df

PUBLIC_DATA_END_EXCL = pd.Timestamp("2026-05-01", tz="UTC")


def _truth_for_period(
    pair: TurbinePair,
    *,
    start: pd.Timestamp,
    end_excl: pd.Timestamp,
    fastlog_dirs: Sequence[Path],
    lidar_dir: Path | None,
) -> pd.DataFrame:
    wtgs = [pair.upstream, pair.downstream]
    fl_df = load_period_fl_df(wtgs, start=start, end_excl=end_excl, fastlog_dirs=fastlog_dirs)
    minute_df = make_minute_df(fl_df, free_stream_wtg=pair.upstream, wtgs=wtgs)
    for wtg in wtgs:
        minute_df[f"{wtg}_normal"] = normal_minutes(pd.DataFrame(fl_df[wtg]), wtg=wtg)

    index = pd.date_range(start, end_excl, freq="1min", inclusive="left", name=TIMESTAMP_COL)
    truth = pd.DataFrame(
        {
            UPSTREAM_WD_COL: minute_df["wd"],
            UPSTREAM_WS_COL: minute_df["ws_raw"],
            UPSTREAM_POWER_COL: minute_df[f"{pair.upstream}_power"],
            UPSTREAM_NORMAL_COL: minute_df[f"{pair.upstream}_normal"],
            DOWNSTREAM_NORMAL_COL: minute_df[f"{pair.downstream}_normal"],
            DOWNSTREAM_POWER_COL: minute_df[f"{pair.downstream}_power"],
            LEFT_LOS_COL: float("nan"),
            RIGHT_LOS_COL: float("nan"),
        }
    ).reindex(index)
    truth[PAIR_COL] = pair.name
    if pair.lidar:
        los = load_zxtm_minute_df(start_dt=start, end_dt_excl=end_excl, lidar_dir=lidar_dir)
        truth[LEFT_LOS_COL] = los[(LOS_RANGE_M, HUB_HEIGHT_M, "Left")].reindex(index)
        truth[RIGHT_LOS_COL] = los[(LOS_RANGE_M, HUB_HEIGHT_M, "Right")].reindex(index)
    return truth[list(TRUTH_COLS)]


def training_truth(
    pair: TurbinePair,
    *,
    start: pd.Timestamp,
    end_excl: pd.Timestamp,
    fastlog_dirs: Sequence[Path] | None = None,
    lidar_dir: Path | None = None,
) -> pd.DataFrame:
    """Return the measured values for ``pair`` from ``start`` to ``end_excl``, one row per minute, as the scorer uses.

    The frame has the ``scoring.TRUTH_COLS`` and is indexed by UTC minute start. ``start`` and ``end_excl`` are
    timezone-aware, in any time zone, and the period must lie in the public datapack: ``ValueError`` is raised if
    it ends after ``PUBLIC_DATA_END_EXCL``. ``fastlog_dirs`` defaults to the configured filestore and ``lidar_dir``
    to ``lidar_data`` in the configured data directory. Both turbines of the pair need 1 Hz fastlog for the period.
    """
    if start.tzinfo is None or end_excl.tzinfo is None:
        msg = "start and end_excl must be timezone-aware"
        raise ValueError(msg)
    start, end_excl = start.tz_convert("UTC"), end_excl.tz_convert("UTC")
    if end_excl > PUBLIC_DATA_END_EXCL:
        msg = f"training truth is only built for the public datapack, which ends before {PUBLIC_DATA_END_EXCL}"
        raise ValueError(msg)
    if end_excl <= start:
        msg = f"end_excl {end_excl} is not after start {start}"
        raise ValueError(msg)
    return _truth_for_period(
        pair,
        start=start,
        end_excl=end_excl,
        fastlog_dirs=fastlog_dirs if fastlog_dirs is not None else [get_filestore_dir()],
        lidar_dir=lidar_dir,
    )
