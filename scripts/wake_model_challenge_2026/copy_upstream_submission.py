"""The simplest valid submission: the downstream turbine does what the upstream turbine does.

Every minute's downstream power is the upstream turbine's power in that minute, and both ZXTM LOS speeds are the
upstream turbine's nacelle wind speed. There is no wake in it, so it is a format check and a baseline to beat, not a
model. It needs only the installed package (``pip install hot-open``), not a clone of the repository:

    python copy_upstream_submission.py --fastlog-dir "<scoring inputs>/turbine_fastlog/Filestore"
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from hot_open.settings import get_out_dir
from hot_open.wake_model_challenge.minute_data import scoring_minute_df
from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_POWER_COL,
    LEFT_LOS_COL,
    RIGHT_LOS_COL,
    UPSTREAM_POWER_COL,
    submission_template,
    write_submission,
)


def copy_upstream_submission(minutes: pd.DataFrame) -> pd.DataFrame:
    """Return a submission filled from ``minutes``, the table ``scoring_minute_df`` gives without a lead."""
    submission = submission_template()
    # a minute with no upstream data is never scored, so any finite value will do there
    submission[DOWNSTREAM_POWER_COL] = minutes[UPSTREAM_POWER_COL].fillna(0.0)
    # the LOS columns are only read in T03 -> T07 rows; filling every row keeps this short
    submission[LEFT_LOS_COL] = minutes["upstream_nacelle_wind_speed_ms"].fillna(0.0)
    submission[RIGHT_LOS_COL] = minutes["upstream_nacelle_wind_speed_ms"].fillna(0.0)
    return submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a submission that copies the upstream turbine.")
    parser.add_argument("--fastlog-dir", type=Path, required=True, help="the scoring inputs' Filestore folder")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    out = args.out if args.out is not None else get_out_dir(dir_name=Path(__file__).stem) / "submission.csv"
    minutes = scoring_minute_df(fastlog_dirs=[args.fastlog_dir])
    write_submission(copy_upstream_submission(minutes), out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
