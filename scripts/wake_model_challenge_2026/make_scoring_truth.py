"""Build the Wakes in the Wild wake steering challenge truth file for the scoring periods.

The truth has one row per submission minute with the columns ``scoring.TRUTH_COLS``: the pair, the upstream
turbine's consensus wind direction, nacelle wind speed and power, both turbines' normal-operation flags, the
downstream turbine's power and, for the LiDAR pair, the ZXTM 126 m hub-height Left and Right LOS minute means.
Direction, speed and power are as ``hot_open.wake_model_challenge.minute_data.make_minute_df`` with the upstream
turbine as the free stream; LOS minute means as ``hot_open.wake_model_challenge.zxtm.load_zxtm_minute_df``.

A turbine operates normally in a minute (``normal_minutes``) when it makes power every second and is never known to
be power limited: its power reduction flag ``PowerRed_PowerRed`` set, or ``ActLimit_Power`` below rated or, for
T11, whose ``ActLimit_Power`` can follow its power, less than ``MIN_ACT_LIMIT_HEADROOM_KW`` above its power. The
loader stops forward-filling at any second without a power or wind speed sample, so on a quiet turbine it drops
``ActLimit_Power`` and ``PowerRed_PowerRed``, which are logged on change, until their next change. Each period is
therefore loaded from midnight, where the loader has a value for both, and they are forward-filled again by
``load_period_fl_df``; a value still missing counts as not limited. Power is forward-filled across logging pauses
up to ``POWER_FFILL_LIMIT_S``.

It only runs where the scoring-day fastlog and ZXTM files are available; they are not in the public datapack, and
the truth file is not published. The DY toggle-state tag is not needed. Fastlog tags are logged on change, so each
scoring day's fastlog needs the previous day too, to forward-fill across midnight, and the next day's
``ActLimit_Power`` and ``PowerRed_PowerRed``, whose midnight values the loader reads to forward-fill them to the end
of the day.

``make_scoring_datapack.py`` assembles those files from a full Filestore, as a participant pack (the upstream
turbines) and an organiser-only pack (the downstream turbines and the ZXTM), and its docstring gives the command
that builds the truth from the two.

The fastlog cache is keyed without the filestore directory, so build the truth with a cache directory
(``HOT_OPEN_CACHE_DIR``) that has not cached these days from another filestore.

Usage::

    python -m scripts.wake_model_challenge_2026.make_scoring_truth \
        --fastlog-dir <Filestore dir> [--fastlog-dir <another>] --lidar-dir <lidar_data dir> [--out <truth.parquet>]

Each ``--fastlog-dir`` holds ``FL/HOT/<serial>/<date>/``; a turbine's period is read from the first one that has
the turbine's folder for the period's start day. The defaults are the configured Filestore and
``<data dir>/lidar_data``.

Run with ``uv sync --group wake-model-challenge`` first.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from hot_open.settings import get_data_dir, get_filestore_dir, get_out_dir
from hot_open.wake_model_challenge.scoring import PAIRS, TRUTH_COLS, submission_timestamps
from hot_open.wake_model_challenge.truth import _truth_for_period
from scripts.logger import setup_logger

logger = logging.getLogger(__name__)


def make_scoring_truth(*, fastlog_dirs: list[Path], lidar_dir: Path) -> pd.DataFrame:
    """Return the truth for every scoring period, indexed like ``submission_timestamps()``."""
    truth = pd.concat(
        [
            _truth_for_period(
                pair, start_dt=start, end_dt_excl=end_excl, fastlog_dirs=fastlog_dirs, lidar_dir=lidar_dir
            )
            for pair in PAIRS
            for start, end_excl in pair.periods
        ]
    ).sort_index()
    truth.index = truth.index.rename(submission_timestamps().name)
    return truth[list(TRUTH_COLS)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Wakes in the Wild wake steering challenge truth file.")
    parser.add_argument("--fastlog-dir", type=Path, action="append", dest="fastlog_dirs")
    parser.add_argument("--lidar-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_dir = get_out_dir(dir_name=Path(__file__).stem)
    setup_logger(out_dir / f"{Path(__file__).stem}.log")
    truth = make_scoring_truth(
        fastlog_dirs=args.fastlog_dirs or [get_filestore_dir()],
        lidar_dir=args.lidar_dir or get_data_dir() / "lidar_data",
    )
    out_path = args.out or out_dir / "scoring_truth.parquet"
    logger.info("Writing: %s", out_path)
    truth.to_parquet(out_path)


if __name__ == "__main__":
    main()
