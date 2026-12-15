"""Measured values in the scorer's format for the Wakes in the Wild wake steering challenge.

``training_truth`` builds, for any pair and any period in the public datapack, the frame that the scorer compares
predictions against: the pair, the upstream turbine's consensus wind direction, nacelle wind speed and power, both
turbines' normal-operation flags, the downstream turbine's power and, for the LiDAR pair, the ZXTM Left and Right
LOS minute means at ``LOS_RANGE_M`` and hub height. ``scoring.score_training`` scores predictions against it.
``training_truth_from_minutes`` builds the same frame from a minute table that is already loaded.

``training_truth_10min`` is for a pair whose downstream turbine has no 1 Hz power in the datapack: it gives the
downstream turbine's 10-minute SCADA power beside 10-minute means of the upstream turbine's minute values.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from hot_open.circular_math import circ_mean_resample_degrees
from hot_open.scada_helpers import load_hot_10min_data
from hot_open.settings import get_data_dir, get_filestore_dir
from hot_open.wake_model_challenge.minute_data import (
    UPSTREAM_SCORED_COL,
    day_blocks,
    minute_df_for_period,
    pair_minute_df,
    upstream_minute_df,
)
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
    UPSTREAM_SCORED_MINUTES_COL,
    UPSTREAM_WD_COL,
    UPSTREAM_WS_COL,
    TurbinePair,
)
from hot_open.wake_model_challenge.zxtm import HUB_HEIGHT_M, LOS_RANGE_M, NoZxtmDataError, load_zxtm_minute_df

logger = logging.getLogger(__name__)

PUBLIC_DATA_END_EXCL = pd.Timestamp("2026-05-01", tz="UTC")
SCADA_POWER_COL = "wtc_ActPower_mean"
MINUTES_PER_TEN_MINUTES = 10


def _truth_for_period(  # noqa: PLR0913
    pair: TurbinePair,
    *,
    start_dt: pd.Timestamp,
    end_dt_excl: pd.Timestamp,
    fastlog_dirs: Sequence[Path],
    lidar_dir: Path | None,
    allow_missing_data: bool = False,
) -> pd.DataFrame:
    wtgs = [pair.upstream, pair.downstream]
    minute_df = minute_df_for_period(
        wtgs,
        free_stream_wtg=pair.upstream,
        start_dt=start_dt,
        end_dt_excl=end_dt_excl,
        fastlog_dirs=fastlog_dirs,
        allow_missing_days=allow_missing_data,
    )
    return _truth_from_minutes(pair, minute_df=minute_df, lidar_dir=lidar_dir, allow_missing_data=allow_missing_data)


def _truth_from_minutes(
    pair: TurbinePair,
    *,
    minute_df: pd.DataFrame,
    lidar_dir: Path | None,
    allow_missing_data: bool,
    los_minutes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    minute_df = pair_minute_df(minute_df, pair=pair)
    start, end_excl = minute_df.index.min(), minute_df.index.max() + pd.Timedelta(minutes=1)
    truth = pd.DataFrame(
        {
            UPSTREAM_WD_COL: minute_df[UPSTREAM_WD_COL],
            UPSTREAM_WS_COL: minute_df[UPSTREAM_WS_COL],
            UPSTREAM_POWER_COL: minute_df[UPSTREAM_POWER_COL],
            UPSTREAM_NORMAL_COL: minute_df[UPSTREAM_NORMAL_COL],
            DOWNSTREAM_NORMAL_COL: minute_df[DOWNSTREAM_NORMAL_COL],
            DOWNSTREAM_POWER_COL: minute_df[DOWNSTREAM_POWER_COL],
            LEFT_LOS_COL: float("nan"),
            RIGHT_LOS_COL: float("nan"),
        }
    )
    truth[PAIR_COL] = pair.name
    if pair.lidar and los_minutes is not None:
        for col, side in ((LEFT_LOS_COL, "Left"), (RIGHT_LOS_COL, "Right")):
            truth[col] = los_minutes[(LOS_RANGE_M, HUB_HEIGHT_M, side)].reindex(truth.index)
    elif pair.lidar:
        blocks = day_blocks(start, end_excl)
        for i, (block_start, block_end_excl) in enumerate(blocks, start=1):
            logger.info("ZXTM minute means: block %d of %d, from %s", i, len(blocks), block_start)
            try:
                los = load_zxtm_minute_df(start_dt=block_start, end_dt_excl=block_end_excl, lidar_dir=lidar_dir)
            except NoZxtmDataError:
                if not allow_missing_data:
                    raise
                logger.warning("no ZXTM data from %s to %s; its LOS values are left empty", block_start, block_end_excl)
                continue
            in_block = (truth.index >= block_start) & (truth.index < block_end_excl)
            for col, side in ((LEFT_LOS_COL, "Left"), (RIGHT_LOS_COL, "Right")):
                truth.loc[in_block, col] = los[(LOS_RANGE_M, HUB_HEIGHT_M, side)].reindex(truth.index[in_block])
    return truth[list(TRUTH_COLS)]


def _check_public_period(start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    if start_dt.tzinfo is None or end_dt_excl.tzinfo is None:
        msg = "start_dt and end_dt_excl must be timezone-aware"
        raise ValueError(msg)
    start_dt, end_dt_excl = start_dt.tz_convert("UTC"), end_dt_excl.tz_convert("UTC")
    if end_dt_excl > PUBLIC_DATA_END_EXCL:
        msg = f"training truth is only built for the public datapack, which ends before {PUBLIC_DATA_END_EXCL}"
        raise ValueError(msg)
    if end_dt_excl <= start_dt:
        msg = f"end_dt_excl {end_dt_excl} is not after start_dt {start_dt}"
        raise ValueError(msg)
    return start_dt, end_dt_excl


def training_truth(
    pair: TurbinePair,
    *,
    start_dt: pd.Timestamp,
    end_dt_excl: pd.Timestamp,
    fastlog_dirs: Sequence[Path] | None = None,
    lidar_dir: Path | None = None,
) -> pd.DataFrame:
    """Return the measured values for ``pair`` from ``start_dt`` to ``end_dt_excl``, one row per minute.

    They are as the scorer uses them.

    The frame has the ``scoring.TRUTH_COLS``, indexed by UTC minute start. ``start_dt`` and ``end_dt_excl`` are
    timezone-aware and must lie in the public datapack (before ``PUBLIC_DATA_END_EXCL``). ``fastlog_dirs`` defaults
    to the configured filestore and ``lidar_dir`` to ``lidar_data`` in the data directory. Both turbines need 1 Hz
    fastlog; otherwise see ``training_truth_10min``. Long periods are loaded in blocks of days; days without data
    leave the values empty.
    """
    start_dt, end_dt_excl = _check_public_period(start_dt, end_dt_excl)
    return _truth_for_period(
        pair,
        start_dt=start_dt,
        end_dt_excl=end_dt_excl,
        fastlog_dirs=fastlog_dirs if fastlog_dirs is not None else [get_filestore_dir()],
        lidar_dir=lidar_dir,
        allow_missing_data=True,
    )


def training_truth_from_minutes(
    pair: TurbinePair,
    *,
    minute_df: pd.DataFrame,
    lidar_dir: Path | None = None,
    los_minutes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return ``training_truth`` for ``pair`` from a minute table you already have, without loading fastlog again.

    ``minute_df`` is from ``minute_df_for_period`` for both turbines with the upstream one as ``free_stream_wtg``,
    renamed by ``pair_minute_df`` or not; extra columns are ignored. For the LiDAR pair the ZXTM is loaded from
    ``lidar_dir`` unless ``los_minutes``, ZXTM minute means from ``zxtm.load_zxtm_minute_df``, is given. The rows
    must lie in the public datapack.
    """
    if len(minute_df) == 0:
        msg = "minute_df has no rows"
        raise ValueError(msg)
    index = pd.DatetimeIndex(minute_df.index)
    _check_public_period(index.min(), index.max() + pd.Timedelta(minutes=1))
    minute_df = pair_minute_df(minute_df.set_axis(index.tz_convert("UTC").rename(TIMESTAMP_COL)), pair=pair)
    needed = [
        UPSTREAM_WD_COL,
        UPSTREAM_WS_COL,
        UPSTREAM_POWER_COL,
        UPSTREAM_NORMAL_COL,
        DOWNSTREAM_NORMAL_COL,
        DOWNSTREAM_POWER_COL,
    ]
    missing = [col for col in needed if col not in minute_df.columns]
    if missing:
        msg = f"minute_df is missing columns {missing}; build it for both turbines of {pair.name}"
        raise ValueError(msg)
    return _truth_from_minutes(
        pair, minute_df=minute_df, lidar_dir=lidar_dir, allow_missing_data=True, los_minutes=los_minutes
    )


def _upstream_minutes_for_period(
    minute_df: pd.DataFrame, pair: TurbinePair, *, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp
) -> pd.DataFrame:
    index = pd.DatetimeIndex(minute_df.index)
    if index.tz is None:
        msg = "minute_df must have a timezone-aware index"
        raise ValueError(msg)
    minute_df = pair_minute_df(minute_df.set_axis(index.tz_convert("UTC").rename(TIMESTAMP_COL)), pair=pair)
    needed = [UPSTREAM_WD_COL, UPSTREAM_WS_COL, UPSTREAM_POWER_COL, UPSTREAM_SCORED_COL]
    missing = [col for col in needed if col not in minute_df.columns]
    if missing:
        msg = (
            f"minute_df is missing columns {missing}; build it for {pair.upstream} with {pair.upstream} "
            "as the free stream"
        )
        raise ValueError(msg)
    minutes = pd.date_range(start_dt, end_dt_excl, freq="1min", inclusive="left", name=TIMESTAMP_COL)
    minute_df = minute_df[needed].reindex(minutes)
    minute_df[UPSTREAM_SCORED_COL] = minute_df[UPSTREAM_SCORED_COL].astype("boolean").fillna(value=False).astype(bool)
    return minute_df


def training_truth_10min(  # noqa: PLR0913
    pair: TurbinePair,
    *,
    start_dt: pd.Timestamp,
    end_dt_excl: pd.Timestamp,
    fastlog_dirs: Sequence[Path] | None = None,
    data_dir: Path | None = None,
    minute_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return 10-minute measured values for ``pair``, with the downstream power from the 10-minute SCADA.

    For a pair whose downstream turbine has no 1 Hz power, such as T07 -> T08. One row per 10 minutes, indexed by UTC
    start; ``start_dt`` and ``end_dt_excl`` must be on 10-minute boundaries in the public datapack. The upstream columns
    are 10-minute means of its minute values: all are NaN unless all ten minutes have direction and power, and wind
    speed also unless all ten have it. ``UPSTREAM_SCORED_MINUTES_COL`` counts the minutes passing the upstream part of
    the scored-minute filter. Whether the downstream turbine operated normally is not known. The upstream fastlog is
    read from ``fastlog_dirs`` unless ``minute_df``, a minute table for the period with the upstream turbine as the free
    stream, is given.
    ``data_dir`` defaults to the configured data directory.
    """
    start_dt, end_dt_excl = _check_public_period(start_dt, end_dt_excl)
    ten_min = pd.Timedelta(minutes=MINUTES_PER_TEN_MINUTES)
    if start_dt != start_dt.floor("10min") or end_dt_excl != end_dt_excl.floor("10min"):
        msg = "start_dt and end_dt_excl must be on 10-minute boundaries"
        raise ValueError(msg)
    if minute_df is None:
        minute_df = upstream_minute_df(
            pair,
            start_dt=start_dt,
            end_dt_excl=end_dt_excl,
            fastlog_dirs=fastlog_dirs if fastlog_dirs is not None else [get_filestore_dir()],
            allow_missing_days=True,
        )
    else:
        minute_df = _upstream_minutes_for_period(minute_df, pair, start_dt=start_dt, end_dt_excl=end_dt_excl)
    means = minute_df[[UPSTREAM_WS_COL, UPSTREAM_POWER_COL]].resample(ten_min).mean()
    wd = circ_mean_resample_degrees(minute_df[[UPSTREAM_WD_COL]], resample_timedelta=ten_min)[UPSTREAM_WD_COL]
    complete = minute_df[[UPSTREAM_WD_COL, UPSTREAM_POWER_COL]].notna().all(axis=1).resample(ten_min).sum()
    complete = complete == MINUTES_PER_TEN_MINUTES
    ws_complete = minute_df[UPSTREAM_WS_COL].notna().resample(ten_min).sum() == MINUTES_PER_TEN_MINUTES
    upstream = pd.DataFrame(
        {
            UPSTREAM_WD_COL: wd.where(complete),
            UPSTREAM_WS_COL: means[UPSTREAM_WS_COL].where(complete & ws_complete),
            UPSTREAM_POWER_COL: means[UPSTREAM_POWER_COL].where(complete),
        }
    )
    upstream[UPSTREAM_SCORED_MINUTES_COL] = minute_df[UPSTREAM_SCORED_COL].resample(ten_min).sum().astype(int)
    scada_df = load_hot_10min_data(
        data_dir=data_dir if data_dir is not None else get_data_dir(),
        wtg_numbers=[int(pair.downstream[1:])],
        start_dt=start_dt,
        end_dt_excl=end_dt_excl,
    )
    index = pd.date_range(start_dt, end_dt_excl, freq=ten_min, inclusive="left", name=TIMESTAMP_COL)
    result = upstream.reindex(index)
    result[DOWNSTREAM_POWER_COL] = scada_df[(pair.downstream, SCADA_POWER_COL)].reindex(index).to_numpy()
    result.insert(0, PAIR_COL, pair.name)
    return result
