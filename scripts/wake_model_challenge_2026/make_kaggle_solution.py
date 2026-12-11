"""Build the private solution file of the Wakes in the Wild wake steering challenge on Kaggle.

Kaggle scores a submission against a solution CSV with the submission's rows, matched by ``row_id``. Each row has
a ``Usage`` of ``Public`` or ``Private``, the leaderboard it counts for. Whole scoring periods are public or
private, so that the public leaderboard says nothing about the private periods. The solution is read by
``kaggle_metric.score``.

Usage::

    python -m scripts.wake_model_challenge_2026.make_kaggle_solution <truth.parquet> --out <solution.csv> \
        --public-period "2026-09-01 02:00" --public-period ...

``truth.parquet`` is from ``make_scoring_truth.py``. Each ``--public-period`` is the UTC start of a scoring period;
the others are private. The script refuses a choice that leaves either leaderboard without scored minutes for
an upstream turbine or without a scored L-R block. The solution, and which periods are public, are not published.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from hot_open.parquet_io import read_parquet
from hot_open.wake_model_challenge.scoring import (
    PAIR_COL,
    ROW_ID_COL,
    SCORING_PERIODS,
    SUBMISSION_COLS,
    TIMESTAMP_COL,
    TIMESTAMP_FORMAT,
    UPSTREAM_POWER_COL,
    VALUE_COLS,
    scored_minutes,
    submission_pairs,
    submission_row_ids,
)
from scripts.wake_model_challenge_2026.kaggle_metric import LIDAR_SCORED_COL, POWER_SCORED_COL, score

logger = logging.getLogger(__name__)

USAGE_COL = "Usage"
PUBLIC = "Public"
PRIVATE = "Private"
SOLUTION_COLS = (*SUBMISSION_COLS, UPSTREAM_POWER_COL, POWER_SCORED_COL, LIDAR_SCORED_COL, USAGE_COL)


def period_usage(public_period_starts: list[pd.Timestamp]) -> pd.Series:
    """Return ``Public`` or ``Private`` for every submission minute: public in the periods starting at the given times.

    ``ValueError`` is raised for a time that is not the start of a scoring period.
    """
    starts = {start for start, _, _ in SCORING_PERIODS}
    unknown = [start for start in public_period_starts if start not in starts]
    if unknown:
        msg = f"not the start of a scoring period: {unknown}; the starts are {sorted(starts)}"
        raise ValueError(msg)
    usage = pd.Series(PRIVATE, index=submission_pairs().index, name=USAGE_COL)
    for start, end_excl, _ in SCORING_PERIODS:
        if start in public_period_starts:
            usage[(usage.index >= start) & (usage.index < end_excl)] = PUBLIC
    return usage


def solution_df(truth: pd.DataFrame, *, public_period_starts: list[pd.Timestamp]) -> pd.DataFrame:
    """Return the solution: one row per submission minute with the ``SOLUTION_COLS``, ``timestamp_utc`` as text.

    ``truth`` has ``scoring.TRUTH_COLS`` on every submission minute. Measured values are kept only where they are
    scored and are 0 elsewhere, so the file has no empty cell. ``ValueError`` is raised if the truth does not cover
    the submission minutes or if either leaderboard's rows cannot be scored.
    """
    pairs = submission_pairs()
    index = pd.DatetimeIndex(truth.index)
    truth = truth.set_axis(index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC"))
    missing = pairs.index.difference(truth.index)
    if len(missing):
        msg = f"truth is missing {len(missing)} submission minutes, e.g. {missing[0]}"
        raise ValueError(msg)
    truth = truth.reindex(pairs.index)
    if not truth[PAIR_COL].eq(pairs).all():
        msg = "truth and submission pairs differ"
        raise ValueError(msg)
    mask = scored_minutes(truth)
    solution = pd.DataFrame({ROW_ID_COL: submission_row_ids().reindex(pairs.index), PAIR_COL: pairs})
    power_cols = [VALUE_COLS[0], UPSTREAM_POWER_COL]
    los_cols = list(VALUE_COLS[1:])
    solution[VALUE_COLS[0]] = truth[VALUE_COLS[0]].where(mask["power"], 0.0)
    solution[los_cols] = truth[los_cols].where(mask["lidar"], 0.0)
    solution[UPSTREAM_POWER_COL] = truth[UPSTREAM_POWER_COL].where(mask["power"], 0.0)
    solution[POWER_SCORED_COL] = mask["power"].astype(int)
    solution[LIDAR_SCORED_COL] = mask["lidar"].astype(int)
    solution[USAGE_COL] = period_usage(public_period_starts)
    if solution[[*power_cols, *los_cols]].isna().any(axis=None):
        msg = "a scored minute has a missing measured value"
        raise ValueError(msg)
    solution.index = pd.DatetimeIndex(solution.index).strftime(TIMESTAMP_FORMAT).rename(TIMESTAMP_COL)
    solution = solution.reset_index()[list(SOLUTION_COLS)]
    for usage in (PUBLIC, PRIVATE):
        rows = solution[solution[USAGE_COL].eq(usage)].drop(columns=USAGE_COL)
        try:
            score(rows, rows[list(SUBMISSION_COLS)], ROW_ID_COL)
        except ValueError as exc:
            msg = f"the {usage} rows cannot be scored: {exc}"
            raise ValueError(msg) from exc
    return solution


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the wake steering challenge's Kaggle solution file.")
    parser.add_argument("truth", type=Path, help="truth parquet from make_scoring_truth.py")
    parser.add_argument("--out", type=Path, required=True, help="solution CSV to write")
    parser.add_argument(
        "--public-period",
        action="append",
        required=True,
        type=lambda text: pd.Timestamp(text, tz="UTC"),
        help="UTC start of a scoring period on the public leaderboard; repeat for each",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    solution = solution_df(read_parquet(args.truth), public_period_starts=args.public_period)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    solution.to_csv(args.out, index=False, lineterminator="\n")
    logger.info("wrote %d rows to %s: %s", len(solution), args.out, solution[USAGE_COL].value_counts().to_dict())


if __name__ == "__main__":
    main()
