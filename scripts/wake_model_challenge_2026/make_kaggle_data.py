"""Build the participant data files of the Wakes in the Wild wake steering challenge on Kaggle.

The files are pre-built minute tables, so a participant can start modelling without loading any 1 Hz fastlog.
They hold exactly what ``hot_open.wake_model_challenge`` computes from the public datapack and from the
scoring-day inputs. Written under ``--out``:

- ``train_<upstream>_<downstream>.parquet``, one per pair: one row per minute of the datapack fastlog period
  (``TRAIN_START`` to ``TRAIN_END_EXCL``), from ``minute_df_for_period`` with the toggle tag and ``pair_minute_df``.
  The free stream is the upstream turbine. For T03 -> T07 the ZXTM Left and Right LOS minute means to predict are
  added as ``scoring.LOS_COLS``. T08 has no 1 Hz data in the datapack, so the T07 -> T08 table has the upstream
  turbine's columns only.
- ``train_T07_T08_10min.parquet``: ``training_truth_10min`` for T07 -> T08, with T08's 10-minute SCADA power, and
  10-minute means of the ``TEN_MINUTE_EXTRA_COLS`` of the minute table.
- ``train_zxtm_minute_means.parquet``: the ZXTM minute means at every range, height and side, as written by
  ``zxtm.write_zxtm_minute_means`` (columns ``<range>|<height>|<side>``); read it with ``zxtm.read_zxtm_minute_means``.
- ``train_zx300_10min.parquet``: the ZX300 ground LiDAR's 10-minute rows, numeric columns only, bad values NaN.
- ``test.parquet``: ``scoring_minute_df`` with ``TEST_MARGIN`` of minutes before and after each period. The rows
  with ``in_period`` are the submission's rows, in its order.
- ``test_zxtm_minute_means.parquet`` and ``test_zx300_10min.parquet``: the two LiDAR tables for the scoring periods
  they are released for, with the same margin: the ZXTM where T07 is the upstream turbine, the ZX300 for T11's.
- ``sample_submission.csv``: a valid submission that copies the upstream turbine (``copy_upstream_submission.py``).
- ``manifest.csv``: every file's path, size and sha256.

Every table is indexed by ``timestamp_utc``, the start of the minute or 10 minutes in UTC, at ``TIME_UNIT``
resolution.

Usage::

    python -m scripts.wake_model_challenge_2026.make_kaggle_data \
        --scoring-fastlog-dir <participant pack>/turbine_fastlog/Filestore \
        --scoring-lidar-dir <participant pack>/lidar_data --out <dir>

Both folders are in the participant pack from ``make_scoring_datapack.py``. The training tables come from
the public datapack in the configured data directory (``HOT_OPEN_DATA_DIR``), downloaded if it is not there. The
fastlog cache is keyed without the filestore directory, so use a cache directory (``HOT_OPEN_CACHE_DIR``) that has
not cached the scoring days from another filestore. The first run loads four months of fastlog for five turbines,
which takes a while. ``--skip-train`` and ``--skip-test`` leave out one half.
"""

import argparse
import logging
from itertools import pairwise
from pathlib import Path

import pandas as pd

from hot_open.lidar_helpers import load_zx_lidar_10min_data
from hot_open.parquet_io import write_parquet_atomic
from hot_open.settings import get_data_dir
from hot_open.wake_model_challenge.minute_data import (
    MAX_LEAD,
    TOGGLE_COL,
    UPSTREAM_YAW_MISALIGNMENT_COL,
    minute_df_for_period,
    pair_minute_df,
    scoring_minute_df,
)
from hot_open.wake_model_challenge.scoring import (
    LEFT_LOS_COL,
    PAIRS,
    RIGHT_LOS_COL,
    TIMESTAMP_COL,
    TurbinePair,
    write_submission,
)
from hot_open.wake_model_challenge.truth import MINUTES_PER_TEN_MINUTES, training_truth_10min
from hot_open.wake_model_challenge.zxtm import (
    HUB_HEIGHT_M,
    LOS_RANGE_M,
    PROBE_RANGES_M,
    SEGMENT_HEIGHTS_M,
    SEGMENT_LEVELS,
    SIDES,
    ZXTM_UNIT_ID,
    NoZxtmDataError,
    load_zxtm_minute_df,
)
from scripts.wake_model_challenge_2026.copy_upstream_submission import copy_upstream_submission
from scripts.wake_model_challenge_2026.make_scoring_datapack import PARTICIPANT_LIDARS, ZX300_UNIT_ID, write_manifest

logger = logging.getLogger(__name__)

TRAIN_START = pd.Timestamp("2026-01-01", tz="UTC")
TRAIN_END_EXCL = pd.Timestamp("2026-05-01", tz="UTC")
TEST_MARGIN = MAX_LEAD
# the turbines with 1 Hz turbine tags in the public datapack
FASTLOG_WTGS = frozenset({"T01", "T02", "T03", "T04", "T05", "T07", "T11", "T13", "T14"})
ZXTM_FILE = "train_zxtm_minute_means.parquet"
ZX300_FILE = "train_zx300_10min.parquet"
TEST_ZXTM_FILE = "test_zxtm_minute_means.parquet"
TEST_ZX300_FILE = "test_zx300_10min.parquet"
ZXTM_UPSTREAM, ZX300_UPSTREAM = (
    next(wtg for wtg, (unit_id, _) in PARTICIPANT_LIDARS.items() if unit_id == wanted)
    for wanted in (ZXTM_UNIT_ID, ZX300_UNIT_ID)
)
TEST_FILE = "test.parquet"
SAMPLE_SUBMISSION_FILE = "sample_submission.csv"
# the timestamp resolution pandas 3 uses, so a table compares equal to what the package builds
TIME_UNIT = "us"
TEN_MINUTE_EXTRA_COLS = ("upstream_nacelle_ti", UPSTREAM_YAW_MISALIGNMENT_COL)


def train_file(pair: TurbinePair) -> str:
    """Return the file name of ``pair``'s training minute table."""
    return f"train_{pair.upstream}_{pair.downstream}.parquet"


def train_10min_file(pair: TurbinePair) -> str:
    """Return the file name of ``pair``'s 10-minute training table."""
    return f"train_{pair.upstream}_{pair.downstream}_10min.parquet"


def write_table(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` to parquet at ``path`` with its index named ``timestamp_utc`` and its times at ``TIME_UNIT``."""
    out = df.copy()
    out.index = pd.DatetimeIndex(out.index).as_unit(TIME_UNIT).rename(TIMESTAMP_COL)
    for col in out.columns:
        if isinstance(out[col].dtype, pd.DatetimeTZDtype):
            out[col] = out[col].dt.as_unit(TIME_UNIT)
    write_parquet_atomic(out, path)


def ten_minute_df(pair: TurbinePair, *, minute_df: pd.DataFrame) -> pd.DataFrame:
    """Return ``training_truth_10min`` for ``minute_df``'s period with means of the ``TEN_MINUTE_EXTRA_COLS``.

    ``minute_df`` is ``pair``'s training minute table, starting and ending on 10-minute boundaries. An extra
    column is NaN in a block where any of its ten minutes is.
    """
    start, end_excl = minute_df.index.min(), minute_df.index.max() + pd.Timedelta(minutes=1)
    ten_min_df = training_truth_10min(pair, start_dt=start, end_dt_excl=end_excl, minute_df=minute_df)
    for col in TEN_MINUTE_EXTRA_COLS:
        blocks = minute_df[col].resample("10min")
        ten_min_df[col] = blocks.mean().where(blocks.count() == MINUTES_PER_TEN_MINUTES).reindex(ten_min_df.index)
    return ten_min_df


def zxtm_minute_means_for_period(
    *, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, lidar_dir: Path | None = None
) -> pd.DataFrame:
    """Return ``load_zxtm_minute_df`` from ``start_dt`` to ``end_dt_excl``, loaded a month at a time.

    ``lidar_dir`` defaults to ``lidar_data`` in the configured data directory. Months without ZXTM data are left
    out, so the result can have fewer minutes than the period, or none.
    """
    edges = [start_dt, *pd.date_range(start_dt, end_dt_excl, freq="MS", inclusive="neither"), end_dt_excl]
    parts = []
    for block_start, block_end_excl in pairwise(edges):
        logger.info("ZXTM minute means from %s", block_start)
        try:
            parts.append(load_zxtm_minute_df(start_dt=block_start, end_dt_excl=block_end_excl, lidar_dir=lidar_dir))
        except NoZxtmDataError:
            logger.warning("no ZXTM data from %s to %s", block_start, block_end_excl)
    if not parts:
        columns = pd.MultiIndex.from_product([PROBE_RANGES_M, SEGMENT_HEIGHTS_M, SIDES], names=SEGMENT_LEVELS)
        return pd.DataFrame(columns=columns, index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    return pd.concat(parts)


def flat_zxtm_columns(minute_means: pd.DataFrame) -> pd.DataFrame:
    """Return ZXTM minute means with ``<range>|<height>|<side>`` columns, as ``zxtm.read_zxtm_minute_means`` reads."""
    flat = minute_means.copy()
    flat.columns = ["|".join(str(level) for level in col) for col in minute_means.columns]
    return flat


def zx300_10min_df(*, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, lidar_dir: Path | None = None) -> pd.DataFrame:
    """Return the ZX300's 10-minute rows from ``start_dt`` to ``end_dt_excl``, bad values NaN, numeric columns only.

    Indexed by the start of the 10 minutes; a 10-minute block the ZX300 has no row for is left out. ``lidar_dir``
    defaults to ``lidar_data`` in the configured data directory.
    """
    zx_df = load_zx_lidar_10min_data(
        data_dir=lidar_dir or get_data_dir() / "lidar_data",
        lidar_unit_id=ZX300_UNIT_ID,
        start_dt=start_dt,
        end_dt_excl=end_dt_excl,
        remove_bad_values=True,
    )
    return zx_df.select_dtypes("number")


def train_minute_df(
    pair: TurbinePair,
    *,
    start_dt: pd.Timestamp = TRAIN_START,
    end_dt_excl: pd.Timestamp = TRAIN_END_EXCL,
    fastlog_dirs: list[Path] | None = None,
    los_minutes: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return ``pair``'s training minute table from ``start_dt`` to ``end_dt_excl``, with columns named by role.

    The downstream turbine's columns are there only if it is one of the ``FASTLOG_WTGS``. For a LiDAR pair,
    ``los_minutes`` (from ``zxtm.load_zxtm_minute_df``) gives the ``scoring.LOS_COLS``. ``fastlog_dirs`` defaults to
    the configured filestore.
    """
    wtgs = [wtg for wtg in (pair.upstream, pair.downstream) if wtg in FASTLOG_WTGS]
    minute_df = minute_df_for_period(
        wtgs,
        free_stream_wtg=pair.upstream,
        start_dt=start_dt,
        end_dt_excl=end_dt_excl,
        fastlog_dirs=fastlog_dirs,
        extra_tags=[TOGGLE_COL],
        allow_missing_days=True,
    )
    minute_df = pair_minute_df(minute_df, pair=pair)
    if pair.lidar:
        if los_minutes is None:
            msg = f"{pair.name} is a LiDAR pair and needs los_minutes"
            raise ValueError(msg)
        for col, side in ((LEFT_LOS_COL, "Left"), (RIGHT_LOS_COL, "Right")):
            minute_df[col] = los_minutes[(LOS_RANGE_M, HUB_HEIGHT_M, side)].reindex(minute_df.index)
    minute_df.insert(0, "pair", pair.name)
    return minute_df


def write_train_files(
    *, out_dir: Path, start_dt: pd.Timestamp = TRAIN_START, end_dt_excl: pd.Timestamp = TRAIN_END_EXCL
) -> None:
    """Write every pair's training table, the 10-minute tables and the two LiDAR tables under ``out_dir``."""
    los_minutes = zxtm_minute_means_for_period(start_dt=start_dt, end_dt_excl=end_dt_excl)
    write_table(flat_zxtm_columns(los_minutes), out_dir / ZXTM_FILE)
    write_table(zx300_10min_df(start_dt=start_dt, end_dt_excl=end_dt_excl), out_dir / ZX300_FILE)
    for pair in PAIRS:
        logger.info("training minutes for %s", pair.name)
        minute_df = train_minute_df(pair, start_dt=start_dt, end_dt_excl=end_dt_excl, los_minutes=los_minutes)
        write_table(minute_df, out_dir / train_file(pair))
        if pair.downstream not in FASTLOG_WTGS:
            write_table(ten_minute_df(pair, minute_df=minute_df), out_dir / train_10min_file(pair))


def widened_scoring_periods(*, upstream: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return the scoring periods where ``upstream`` is the upstream turbine, each widened by ``TEST_MARGIN``."""
    return sorted(
        (start_dt - TEST_MARGIN, end_dt_excl + TEST_MARGIN)
        for pair in PAIRS
        if pair.upstream == upstream
        for start_dt, end_dt_excl in pair.periods
    )


def scoring_zxtm_minute_means(*, lidar_dir: Path) -> pd.DataFrame:
    """Return the ZXTM minute means over the ``widened_scoring_periods`` of the turbine it is released for."""
    parts = [
        zxtm_minute_means_for_period(start_dt=start_dt, end_dt_excl=end_dt_excl, lidar_dir=lidar_dir)
        for start_dt, end_dt_excl in widened_scoring_periods(upstream=ZXTM_UPSTREAM)
    ]
    return pd.concat(parts)


def scoring_zx300_10min_df(*, lidar_dir: Path) -> pd.DataFrame:
    """Return ``zx300_10min_df`` over the ``widened_scoring_periods`` of the turbine it is released for."""
    parts = [
        zx300_10min_df(start_dt=start_dt.floor("10min"), end_dt_excl=end_dt_excl.ceil("10min"), lidar_dir=lidar_dir)
        for start_dt, end_dt_excl in widened_scoring_periods(upstream=ZX300_UPSTREAM)
    ]
    return pd.concat(parts)


def write_test_files(*, out_dir: Path, scoring_fastlog_dir: Path, scoring_lidar_dir: Path) -> None:
    """Write the scoring-day minute table, its LiDAR tables and the sample submission under ``out_dir``."""
    minutes = scoring_minute_df(fastlog_dirs=[scoring_fastlog_dir], lead=TEST_MARGIN, trail=TEST_MARGIN)
    write_table(minutes, out_dir / TEST_FILE)
    write_table(flat_zxtm_columns(scoring_zxtm_minute_means(lidar_dir=scoring_lidar_dir)), out_dir / TEST_ZXTM_FILE)
    write_table(scoring_zx300_10min_df(lidar_dir=scoring_lidar_dir), out_dir / TEST_ZX300_FILE)
    write_submission(copy_upstream_submission(minutes[minutes["in_period"]]), out_dir / SAMPLE_SUBMISSION_FILE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the wake steering challenge's Kaggle data files.")
    parser.add_argument("--scoring-fastlog-dir", type=Path, default=None, help="the participant pack's Filestore")
    parser.add_argument("--scoring-lidar-dir", type=Path, default=None, help="the participant pack's lidar_data")
    parser.add_argument("--out", type=Path, required=True, help="folder to write the files in")
    parser.add_argument("--skip-train", action="store_true", help="do not write the training files")
    parser.add_argument("--skip-test", action="store_true", help="do not write the scoring-day files")
    args = parser.parse_args()
    if not args.skip_test and (args.scoring_fastlog_dir is None or args.scoring_lidar_dir is None):
        parser.error("--scoring-fastlog-dir and --scoring-lidar-dir are needed unless --skip-test")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.skip_train:
        write_train_files(out_dir=args.out)
    if not args.skip_test:
        write_test_files(
            out_dir=args.out, scoring_fastlog_dir=args.scoring_fastlog_dir, scoring_lidar_dir=args.scoring_lidar_dir
        )
    manifest = write_manifest(args.out)
    logger.info("wrote %d files, %s bytes, in %s", len(manifest), f"{int(manifest['size_bytes'].sum()):,}", args.out)


if __name__ == "__main__":
    main()
