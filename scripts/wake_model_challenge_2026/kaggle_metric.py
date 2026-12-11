"""Kaggle metric of the Wakes in the Wild wake steering challenge.

This file is pasted whole into the competition's metric notebook on Kaggle, so it needs only pandas and numpy and
repeats the constants of ``hot_open.wake_model_challenge.scoring``; a test keeps the two the same. ``score`` gives
what ``scoring.score_submission`` gives when it is called with every row.

Kaggle calls ``score`` twice, once with the solution rows whose ``Usage`` is ``Public`` and once with the
``Private`` ones, each time with the same rows of the submission. Either set of rows must have scored minutes for
every upstream turbine and a scored L-R block, so whole scoring periods go to one or the other
(``make_kaggle_solution.py``).

The solution has a submission's columns, holding the measured values, and three more: ``upstream_power_kW``,
``power_scored`` and ``lidar_scored``, the last two 1 on the minutes ``scoring.scored_minutes`` marks and 0 elsewhere.
Rows are matched by ``row_id``: Kaggle refuses a time column as the row id. Each row's ``timestamp_utc`` must still
match the solution's, and the solution's times form the L-R blocks.
"""

import numpy as np
import pandas as pd

TIMESTAMP_COL = "timestamp_utc"
PAIR_COL = "pair"
DOWNSTREAM_POWER_COL = "downstream_power_kW"
LEFT_LOS_COL = "zxtm_126m_left_los_ms"
RIGHT_LOS_COL = "zxtm_126m_right_los_ms"
LOS_COLS = [LEFT_LOS_COL, RIGHT_LOS_COL]
UPSTREAM_POWER_COL = "upstream_power_kW"
POWER_SCORED_COL = "power_scored"
LIDAR_SCORED_COL = "lidar_scored"

UPSTREAM_OF_PAIR = {"T03->T07": "T03", "T11->T14": "T11", "T07->T08": "T07", "T07->T04": "T07"}
UPSTREAM_WTGS = ("T03", "T11", "T07")
LIDAR_PAIRS = ("T03->T07",)
MAX_ABS_POWER_ERROR = 1.0
POWER_NORMALISER = 0.4
LR_NORMALISER_PCT = 20.0
POWER_WEIGHT = 0.25
LR_WEIGHT = 0.25
LIDAR_BLOCK = "10min"
MIN_LIDAR_MINUTES_PER_BLOCK = 5


class ParticipantVisibleError(Exception):
    """An error whose message Kaggle shows to the participant."""


def _left_minus_right_pct(left: pd.Series, right: pd.Series) -> pd.Series:
    mean = (left.abs() + right.abs()) / 2
    return (100 * (left.abs() - right.abs()) / mean.where(mean > 0)).fillna(0.0)


def _rmse(error: pd.Series) -> float:
    return float(np.sqrt((error**2).mean()))


def _utc_times(times: pd.Series) -> pd.DatetimeIndex:
    """Return ``times``, text or datetimes, as UTC times; unreadable ones are NaT."""
    return pd.DatetimeIndex(pd.to_datetime(times.astype(str), utc=True, format="ISO8601", errors="coerce"))


def _row_ids(ids: pd.Series, row_id_column_name: str) -> pd.Index:
    """Return ``ids`` as integers, so ``7``, ``"7"`` and ``7.0`` match; raise for one that is not an integer."""
    numbers = pd.to_numeric(ids, errors="coerce")
    bad = numbers.isna() | (numbers % 1 != 0)
    if bad.any():
        msg = f"{row_id_column_name} must be an integer, got {ids[bad].iloc[0]!r}"
        raise ParticipantVisibleError(msg)
    return pd.Index(numbers.astype("int64"), name=row_id_column_name)


def _submission_values(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> pd.DataFrame:
    """Return the submission's value columns as numbers on the solution's rows, or raise for an invalid one."""
    required = (row_id_column_name, TIMESTAMP_COL, PAIR_COL, DOWNSTREAM_POWER_COL, *LOS_COLS)
    missing_cols = [col for col in required if col not in submission.columns]
    if missing_cols:
        msg = f"submission is missing columns {missing_cols}"
        raise ParticipantVisibleError(msg)
    ids = _row_ids(submission[row_id_column_name], row_id_column_name)
    if ids.duplicated().any():
        msg = f"submission has duplicated {row_id_column_name} values, e.g. {ids[ids.duplicated()][0]}"
        raise ParticipantVisibleError(msg)
    submission = submission.set_index(ids)
    not_submitted = solution.index.difference(submission.index)
    if len(not_submitted):
        msg = f"submission is missing {len(not_submitted)} rows, e.g. {not_submitted[0]}"
        raise ParticipantVisibleError(msg)
    extra = submission.index.difference(solution.index)
    if len(extra):
        msg = f"submission has {len(extra)} rows that are not in the sample submission, e.g. {extra[0]}"
        raise ParticipantVisibleError(msg)
    submission = submission.reindex(solution.index)
    wrong_time = pd.Series(
        _utc_times(submission[TIMESTAMP_COL]) != _utc_times(solution[TIMESTAMP_COL]), index=solution.index
    )
    if wrong_time.any():
        msg = (
            f"submission has {int(wrong_time.sum())} rows whose {TIMESTAMP_COL} is not the sample submission's for "
            f"their {row_id_column_name}, e.g. {row_id_column_name} {wrong_time.idxmax()}"
        )
        raise ParticipantVisibleError(msg)
    wrong_pair = submission[PAIR_COL].astype(str).ne(solution[PAIR_COL])
    if wrong_pair.any():
        msg = (
            f"submission has {int(wrong_pair.sum())} rows with the wrong {PAIR_COL}, e.g. at {wrong_pair.idxmax()}: "
            "keep the sample submission's"
        )
        raise ParticipantVisibleError(msg)
    values = submission[[DOWNSTREAM_POWER_COL, *LOS_COLS]].apply(pd.to_numeric, errors="coerce")
    finite = pd.DataFrame(np.isfinite(values.to_numpy(dtype=float)), index=values.index, columns=values.columns)
    lidar_rows = solution[PAIR_COL].isin(LIDAR_PAIRS)
    if not finite[DOWNSTREAM_POWER_COL].all():
        bad = ~finite[DOWNSTREAM_POWER_COL]
        msg = f"{DOWNSTREAM_POWER_COL} is missing or not finite in {int(bad.sum())} rows, e.g. at {bad.idxmax()}"
        raise ParticipantVisibleError(msg)
    bad_los = lidar_rows & ~finite[LOS_COLS].all(axis=1)
    if bad_los.any():
        msg = (
            f"an LOS speed is missing or not finite in {int(bad_los.sum())} {LIDAR_PAIRS[0]} rows, "
            f"e.g. at {bad_los.idxmax()}"
        )
        raise ParticipantVisibleError(msg)
    negative = lidar_rows & values[LOS_COLS].lt(0).any(axis=1)
    if negative.any():
        msg = f"an LOS speed is negative in {int(negative.sum())} {LIDAR_PAIRS[0]} rows, e.g. at {negative.idxmax()}"
        raise ParticipantVisibleError(msg)
    return values


def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
    """Return the challenge score of ``submission`` on the rows of ``solution``; lower is better.

    0.25 x each upstream turbine's power RMSE / 0.4, plus 0.25 x the L-R RMSE / 20. The power error of a scored
    minute is (predicted - measured downstream power) / measured upstream power, capped at +/- 1. The L-R error of a
    10-minute block with at least 5 LiDAR-scored minutes is the difference, in percentage points, between the
    predicted and the measured 100 (L - R) / ((L + R) / 2) of the block means of L and R.

    >>> ids = [f"2026-09-01T02:{m:02d}:00Z" for m in range(5)] + ["2026-06-11T02:00:00Z", "2026-07-18T21:00:00Z"]
    >>> pairs = ["T03->T07"] * 5 + ["T11->T14", "T07->T04"]
    >>> solution = pd.DataFrame({"row_id": range(7), "timestamp_utc": ids, "pair": pairs,
    ...     "downstream_power_kW": 700.0, "zxtm_126m_left_los_ms": 11.0, "zxtm_126m_right_los_ms": 9.0,
    ...     "upstream_power_kW": 1000.0, "power_scored": 1, "lidar_scored": [1] * 5 + [0, 0]})
    >>> submission = solution[["row_id", "timestamp_utc", "pair", "downstream_power_kW",
    ...     "zxtm_126m_left_los_ms", "zxtm_126m_right_los_ms"]].copy()
    >>> score(solution.copy(), submission.copy(), "row_id")
    0.0
    >>> submission["downstream_power_kW"] += 400.0
    >>> submission["zxtm_126m_left_los_ms"] = submission["zxtm_126m_right_los_ms"] = 10.0
    >>> round(score(solution.copy(), submission.copy(), "row_id"), 6)
    1.0
    """
    solution = solution.set_index(_row_ids(solution[row_id_column_name], row_id_column_name))
    values = _submission_values(solution, submission, row_id_column_name)
    power_scored = solution[POWER_SCORED_COL].astype(int).eq(1)
    lidar_scored = solution[LIDAR_SCORED_COL].astype(int).eq(1)
    upstream = solution[PAIR_COL].map(UPSTREAM_OF_PAIR)

    total = 0.0
    for wtg in UPSTREAM_WTGS:
        scored = power_scored & upstream.eq(wtg)
        if not scored.any():
            msg = f"the solution rows have no scored power minutes for {wtg}"
            raise ValueError(msg)
        error = (values.loc[scored, DOWNSTREAM_POWER_COL] - solution.loc[scored, DOWNSTREAM_POWER_COL]) / solution.loc[
            scored, UPSTREAM_POWER_COL
        ]
        total += POWER_WEIGHT * _rmse(error.clip(-MAX_ABS_POWER_ERROR, MAX_ABS_POWER_ERROR)) / POWER_NORMALISER

    measured = solution.loc[lidar_scored, LOS_COLS].astype(float)
    predicted = values.loc[lidar_scored, LOS_COLS]
    block = _utc_times(solution.loc[lidar_scored, TIMESTAMP_COL]).floor(LIDAR_BLOCK)
    minutes = measured.groupby(block).size()
    blocks = minutes.index[minutes >= MIN_LIDAR_MINUTES_PER_BLOCK]
    if not len(blocks):
        msg = "the solution rows have no scored L-R blocks"
        raise ValueError(msg)
    measured_means = measured.groupby(block).mean().loc[blocks]
    predicted_means = predicted.groupby(block).mean().loc[blocks]
    lr_error = _left_minus_right_pct(predicted_means[LEFT_LOS_COL], predicted_means[RIGHT_LOS_COL]) - (
        _left_minus_right_pct(measured_means[LEFT_LOS_COL], measured_means[RIGHT_LOS_COL])
    )
    return total + LR_WEIGHT * _rmse(lr_error) / LR_NORMALISER_PCT
