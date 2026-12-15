"""Scoring for the Wakes in the Wild wake steering challenge.

The challenge has four turbine pairs (``PAIRS``): an upstream turbine and a downstream turbine in its wake.
T03 is upstream of T07, T11 of T14 and T07 of T08 and T04. Each scoring period belongs to one pair.

A submission is one CSV with a row for every minute of every scoring period (``submission_timestamps()``) and
columns ``SUBMISSION_COLS``: the row number in the template, the minute start in UTC, the pair, the downstream
turbine's minute-mean power and,
for T03 -> T07 minutes only, the ZXTM 126 m range, 59 m segment height Left and Right LOS speed minute means. The
LOS columns are ignored, and may be blank, in the other pairs' minutes. ``TEMPLATE_PATH`` is a blank one with the
row number, timestamp and pair filled in. Kaggle matches rows by ``ROW_ID_COL``, as it cannot use a time column.

The scorer picks the scored minutes from the truth file: upstream consensus wind direction in the pair's window
(the bearing of the upstream turbine from the downstream one +/- ``WD_HALF_WIDTH_DEG``),
upstream power in ``UPSTREAM_POWER_RANGE_KW`` and both turbines operating normally all minute. A minute is
LiDAR-scored when it is scored and has both measured LOS values.

- power error, per scored minute = (predicted downstream - measured downstream) / measured upstream, clipped to
  +/- ``MAX_ABS_POWER_ERROR``;
- L-R error, per ``LIDAR_BLOCK`` block with at least ``MIN_LIDAR_MINUTES_PER_BLOCK`` LiDAR-scored minutes: L and
  R are each averaged over those minutes, predicted and measured alike, and the error is the difference between
  the predicted and measured L-R = 100 (|L| - |R|) / ((|L| + |R|) / 2), in percentage points.

There is one power term per upstream turbine (T03, T11, T07), each the RMSE of the power error pooled over that
turbine's periods, and one L-R term, the RMSE over blocks::

    score = POWER_WEIGHT sum(RMSE(power error) / POWER_NORMALISER) + LR_WEIGHT RMSE(L-R error) / LR_NORMALISER_PCT

Lower is better. The normalisers are about the errors of a model that ignores steering on T03 -> T07, so about 1
is no better than ignoring steering there. ``overall_score`` is this formula, ``score_training`` gives the terms
for any truth frame and ``score_training_by`` for groups of its minutes. ``score_training_10min`` is an approximate
check for a pair whose downstream turbine only has 10-minute power in the datapack.

Usage::

    python -m hot_open.wake_model_challenge.scoring <submission.csv> <truth.parquet>

``write_submission()`` validates a filled-in ``submission_template()`` and writes it as such a CSV. Regenerate
the blank template with ``write_submission_template()``.
"""

import argparse
import json
import sys
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from hot_open.parquet_io import read_parquet

WD_HALF_WIDTH_DEG = 15.0


@dataclass(frozen=True)
class TurbinePair:
    """An upstream turbine, the downstream turbine in its wake, and when and in which directions they are scored.

    ``bearing_deg`` is the bearing of the upstream turbine from the downstream one, to the nearest degree.
    """

    name: str
    upstream: str
    downstream: str
    bearing_deg: float
    periods: tuple[tuple[pd.Timestamp, pd.Timestamp], ...]
    lidar: bool = False

    @property
    def wd_range_deg(self) -> tuple[float, float]:
        """Return the scored wind direction window, ``bearing_deg`` +/- ``WD_HALF_WIDTH_DEG``, end exclusive."""
        return (self.bearing_deg - WD_HALF_WIDTH_DEG, self.bearing_deg + WD_HALF_WIDTH_DEG)


def _periods(*start_end_excl: tuple[str, str]) -> tuple[tuple[pd.Timestamp, pd.Timestamp], ...]:
    return tuple((pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")) for start, end in start_end_excl)


PAIRS = (
    TurbinePair(
        name="T03->T07",
        upstream="T03",
        downstream="T07",
        bearing_deg=209.0,
        periods=_periods(
            ("2026-09-01 02:00", "2026-09-01 04:30"),
            ("2026-09-04 03:00", "2026-09-04 07:00"),
            ("2026-10-04 00:00", "2026-10-04 04:00"),
            ("2026-11-14 13:00", "2026-11-14 19:30"),
        ),
        lidar=True,
    ),
    TurbinePair(
        name="T11->T14",
        upstream="T11",
        downstream="T14",
        bearing_deg=238.0,
        periods=_periods(
            ("2026-06-11 02:00", "2026-06-11 06:30"),
            ("2026-07-30 23:30", "2026-07-31 07:00"),
            ("2026-10-16 04:30", "2026-10-16 08:30"),
        ),
    ),
    TurbinePair(
        name="T07->T08",
        upstream="T07",
        downstream="T08",
        bearing_deg=276.0,
        periods=_periods(("2026-10-10 20:00", "2026-10-11 00:00")),
    ),
    TurbinePair(
        name="T07->T04",
        upstream="T07",
        downstream="T04",
        bearing_deg=327.0,
        periods=_periods(("2026-07-18 21:00", "2026-07-19 00:00"), ("2026-08-20 15:30", "2026-08-21 00:00")),
    ),
)
PAIRS_BY_NAME = {pair.name: pair for pair in PAIRS}
UPSTREAM_WTGS = tuple(dict.fromkeys(pair.upstream for pair in PAIRS))
# (start, end exclusive, pair name), in time order
SCORING_PERIODS = tuple(sorted((start, end, pair.name) for pair in PAIRS for start, end in pair.periods))

UPSTREAM_POWER_RANGE_KW = (250.0, 2250.0)
# An error of 1 is the upstream turbine's whole output. In a few minutes the downstream turbine makes several times
# the upstream turbine's power, which no model can predict; uncapped, those minutes would decide the score.
MAX_ABS_POWER_ERROR = 1.0
POWER_NORMALISER = 0.4
LR_NORMALISER_PCT = 20.0
POWER_WEIGHT = 0.25
LR_WEIGHT = 0.25
LIDAR_BLOCK = "10min"
MIN_LIDAR_MINUTES_PER_BLOCK = 5
LIDAR_MINUTES_COL = "lidar_minutes"
UPSTREAM_SCORED_MINUTES_COL = "upstream_scored_minutes"
MIN_UPSTREAM_SCORED_MINUTES_PER_10MIN = 8

ROW_ID_COL = "row_id"
TIMESTAMP_COL = "timestamp_utc"
PAIR_COL = "pair"
DOWNSTREAM_POWER_COL = "downstream_power_kW"
LEFT_LOS_COL = "zxtm_126m_left_los_ms"
RIGHT_LOS_COL = "zxtm_126m_right_los_ms"
LOS_COLS = (LEFT_LOS_COL, RIGHT_LOS_COL)
VALUE_COLS = (DOWNSTREAM_POWER_COL, *LOS_COLS)
SUBMISSION_COLS = (ROW_ID_COL, TIMESTAMP_COL, PAIR_COL, *VALUE_COLS)

UPSTREAM_WD_COL = "upstream_consensus_wind_direction_deg"
UPSTREAM_WS_COL = "upstream_nacelle_wind_speed_ms"
UPSTREAM_TI_COL = "upstream_nacelle_ti"
UPSTREAM_POWER_COL = "upstream_power_kW"
UPSTREAM_NORMAL_COL = "upstream_normal"
DOWNSTREAM_NORMAL_COL = "downstream_normal"
TRUTH_COLS = (
    PAIR_COL,
    UPSTREAM_WD_COL,
    UPSTREAM_WS_COL,
    UPSTREAM_POWER_COL,
    UPSTREAM_NORMAL_COL,
    DOWNSTREAM_NORMAL_COL,
    *VALUE_COLS,
)

TEMPLATE_PATH = Path(__file__).parent / "submission_template.csv"
TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def submission_pairs() -> pd.Series:
    """Return the pair name of every minute start of every scoring period, indexed by the UTC minute, in time order."""
    parts = [
        pd.Series(name, index=pd.date_range(start, end_excl, freq="1min", inclusive="left"))
        for start, end_excl, name in SCORING_PERIODS
    ]
    pairs = pd.concat(parts)
    pairs.index = pairs.index.rename(TIMESTAMP_COL)
    return pairs.rename(PAIR_COL)


def submission_timestamps() -> pd.DatetimeIndex:
    """Return the start of every minute of every scoring period, in UTC and time order."""
    return pd.DatetimeIndex(submission_pairs().index)


def submission_row_ids() -> pd.Series:
    """Return the ``ROW_ID_COL`` of every submission minute, 0 upwards in time order, indexed by the UTC minute."""
    timestamps = submission_timestamps()
    return pd.Series(np.arange(len(timestamps)), index=timestamps, name=ROW_ID_COL)


def submission_template() -> pd.DataFrame:
    """Return a blank submission indexed by timestamp: every row id, its pair, empty value columns."""
    template = submission_pairs().to_frame()
    template.insert(0, ROW_ID_COL, submission_row_ids().to_numpy())
    for col in VALUE_COLS:
        template[col] = np.nan
    return template


def _submission_csv_frame(submission: pd.DataFrame) -> pd.DataFrame:
    """Return ``submission``, indexed by UTC minute, as its CSV rows: ``SUBMISSION_COLS`` first, timestamps as text."""
    out = submission.copy()
    out.index = pd.DatetimeIndex(out.index).strftime(TIMESTAMP_FORMAT).rename(TIMESTAMP_COL)
    out = out.reset_index()
    first = [col for col in SUBMISSION_COLS if col in out.columns]
    return out[first + [col for col in out.columns if col not in first]]


def write_submission_template(path: Path = TEMPLATE_PATH) -> None:
    """Write the blank submission CSV to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _submission_csv_frame(submission_template()).to_csv(path, index=False, lineterminator="\n")


def _lidar_minutes(pairs: pd.Series) -> pd.Series:
    return pairs.map({pair.name: pair.lidar for pair in PAIRS}).astype(bool)


def validate_submission(submission: pd.DataFrame) -> pd.DataFrame:
    """Return the pair and value columns of ``submission`` indexed by UTC minute in template order.

    ``submission`` has the ``SUBMISSION_COLS`` as columns; extra columns are ignored. ``ValueError`` is raised if a
    column is missing, a timestamp is missing, duplicated or extra, a row id or pair differs from the template's, a
    downstream
    power is not finite, or, in a LiDAR pair's minutes, an LOS speed is not finite or is negative. The ZXTM reports
    LOS speed magnitudes; zero is allowed. LOS values in other pairs' minutes are returned as NaN.
    """
    missing_cols = [col for col in SUBMISSION_COLS if col not in submission.columns]
    if missing_cols:
        msg = f"submission is missing columns {missing_cols}"
        raise ValueError(msg)
    timestamps = pd.DatetimeIndex(pd.to_datetime(submission[TIMESTAMP_COL], utc=True, format="ISO8601"))
    duplicated = timestamps[timestamps.duplicated()].unique()
    if len(duplicated):
        msg = f"submission has {len(duplicated)} duplicated timestamps, e.g. {duplicated[0]}"
        raise ValueError(msg)
    expected_pairs = submission_pairs()
    expected = pd.DatetimeIndex(expected_pairs.index)
    missing = expected.difference(timestamps)
    extra = timestamps.difference(expected)
    if len(missing) or len(extra):
        msg = (
            f"submission has {len(missing)} missing timestamps {list(missing[:3])} "
            f"and {len(extra)} extra {list(extra[:3])}"
        )
        raise ValueError(msg)
    row_ids = pd.to_numeric(submission[ROW_ID_COL], errors="coerce").set_axis(timestamps).reindex(expected)
    wrong_id = pd.Series(row_ids.to_numpy() != submission_row_ids().to_numpy(), index=expected)
    if wrong_id.any():
        msg = (
            f"submission has {wrong_id.sum()} minutes with the wrong {ROW_ID_COL}, e.g. {row_ids[wrong_id].iloc[0]!r} "
            f"at {wrong_id.idxmax()} where the template has {submission_row_ids()[wrong_id].iloc[0]}"
        )
        raise ValueError(msg)
    pairs = submission[PAIR_COL].astype(str).set_axis(timestamps).reindex(expected)
    wrong_pair = pd.Series(pairs.to_numpy() != expected_pairs.to_numpy(), index=pairs.index)
    if wrong_pair.any():
        msg = (
            f"submission has {wrong_pair.sum()} minutes with the wrong pair, e.g. {pairs[wrong_pair].iloc[0]!r} "
            f"at {wrong_pair.idxmax()} where the template has {expected_pairs[wrong_pair].iloc[0]!r}"
        )
        raise ValueError(msg)
    values = submission[list(VALUE_COLS)].apply(pd.to_numeric, errors="coerce").set_axis(timestamps).reindex(expected)
    lidar = _lidar_minutes(expected_pairs).to_numpy()
    values.loc[~lidar, list(LOS_COLS)] = np.nan
    required = values.to_numpy(dtype=float)
    required_mask = np.column_stack([np.ones(len(values), dtype=bool), lidar, lidar])
    not_finite = required_mask & ~np.isfinite(required)
    if not_finite.any():
        rows, cols = np.nonzero(not_finite)
        msg = (
            f"submission has {not_finite.sum()} missing or non-finite values, "
            f"e.g. {VALUE_COLS[cols[0]]} at {values.index[rows[0]]}"
        )
        raise ValueError(msg)
    negative = values[list(LOS_COLS)].lt(0).any(axis=1)
    if negative.any():
        msg = f"submission has {negative.sum()} minutes with a negative LOS speed, e.g. {negative.idxmax()}"
        raise ValueError(msg)
    return pd.concat([pairs, values], axis=1)


def read_submission(path: str | Path) -> pd.DataFrame:
    """Read and validate a submission CSV; see ``validate_submission``."""
    return validate_submission(pd.read_csv(Path(path), dtype={TIMESTAMP_COL: str, PAIR_COL: str}))


def _utc_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with its index as a UTC ``DatetimeIndex``; a naive index is taken to be UTC."""
    index = pd.DatetimeIndex(df.index)
    out = df.copy()
    out.index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    return out


def write_submission(submission: pd.DataFrame, path: str | Path) -> None:
    """Validate ``submission`` and write it to ``path`` as a submission CSV.

    ``submission`` is indexed by minute start (UTC; a naive index is taken to be UTC) with the pair and value
    columns, like ``submission_template()`` with its value columns filled in. The ``ROW_ID_COL`` is added from the
    template if absent. ``ValueError`` is raised, and nothing written, if it is not valid.
    """
    out = _utc_index(submission)
    if ROW_ID_COL not in out.columns:
        out.insert(0, ROW_ID_COL, submission_row_ids().reindex(out.index).astype("Int64").to_numpy())
    out = _submission_csv_frame(out)
    validate_submission(out)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, lineterminator="\n")


def scored_minutes(truth: pd.DataFrame) -> pd.DataFrame:
    """Return boolean ``power`` and ``lidar`` columns marking the minutes of ``truth`` each score term uses.

    ``truth`` has the ``TRUTH_COLS``; the direction window is the minute's pair's. Missing values never count as
    in range or normal, and only LiDAR pairs' minutes count for ``lidar``.
    """
    lo = truth[PAIR_COL].map({pair.name: pair.wd_range_deg[0] for pair in PAIRS})
    hi = truth[PAIR_COL].map({pair.name: pair.wd_range_deg[1] for pair in PAIRS})
    power = (
        truth[UPSTREAM_WD_COL].ge(lo)
        & truth[UPSTREAM_WD_COL].lt(hi)
        & truth[UPSTREAM_NORMAL_COL].astype("boolean").fillna(value=False)
        & truth[DOWNSTREAM_NORMAL_COL].astype("boolean").fillna(value=False)
        & truth[UPSTREAM_POWER_COL].ge(UPSTREAM_POWER_RANGE_KW[0])
        & truth[UPSTREAM_POWER_COL].lt(UPSTREAM_POWER_RANGE_KW[1])
        & truth[DOWNSTREAM_POWER_COL].notna()
    ).astype(bool)
    lidar = power & _lidar_minutes(truth[PAIR_COL]) & truth[LEFT_LOS_COL].notna() & truth[RIGHT_LOS_COL].notna()
    return pd.DataFrame({"power": power, "lidar": lidar}, index=truth.index)


def left_minus_right_pct(*, left: pd.Series, right: pd.Series) -> pd.Series:
    """Return 100 (|L| - |R|) / ((|L| + |R|) / 2), and 0 where both are zero."""
    mean = (left.abs() + right.abs()) / 2
    return (100 * (left.abs() - right.abs()) / mean.where(mean > 0)).fillna(0.0)


def _rmse(err: pd.Series) -> float:
    return float(np.sqrt((err**2).mean()))


def score_submission(submission: pd.DataFrame, *, truth: pd.DataFrame) -> dict[str, float | int]:
    """Return the score, every RMSE term and its scored minute count.

    ``submission`` is as returned by ``validate_submission``; ``truth`` has the ``TRUTH_COLS``, indexed by UTC
    minute start, and must cover every submission timestamp with the same pair. The power terms are keyed by
    upstream turbine, e.g. ``power_rmse_T03`` and ``power_minutes_T03``; the L-R term also has ``lidar_blocks``.
    """
    submission = _utc_index(submission)
    truth = _utc_index(truth)
    not_in_truth = submission.index.difference(truth.index)
    if len(not_in_truth):
        msg = f"truth is missing {len(not_in_truth)} submission timestamps, e.g. {not_in_truth[0]}"
        raise ValueError(msg)
    truth = truth.reindex(submission.index)
    if not truth[PAIR_COL].eq(submission[PAIR_COL]).all():
        msg = "truth and submission pairs differ"
        raise ValueError(msg)
    terms = _score_terms(submission, truth)
    return {"score": overall_score(terms), **terms}


def overall_score(terms: Mapping[str, float | int]) -> float:
    """Return the challenge score from the RMSE terms of ``score_submission`` or ``score_training``.

    That is ``POWER_WEIGHT`` times each upstream turbine's power RMSE over ``POWER_NORMALISER``, plus ``LR_WEIGHT``
    times the L-R RMSE over ``LR_NORMALISER_PCT``. All four terms are needed: ``ValueError`` is raised, naming the
    term, if an upstream turbine has no scored power minutes or no LiDAR block is scored, as for a training
    truth that holds one pair.
    """
    score = 0.0
    for wtg in UPSTREAM_WTGS:
        if f"power_rmse_{wtg}" not in terms:
            msg = f"no scored power minutes for {wtg}"
            raise ValueError(msg)
        score += POWER_WEIGHT * float(terms[f"power_rmse_{wtg}"]) / POWER_NORMALISER
    if "lr_rmse_pct_points" not in terms:
        msg = "no scored LiDAR blocks"
        raise ValueError(msg)
    score += LR_WEIGHT * float(terms["lr_rmse_pct_points"]) / LR_NORMALISER_PCT
    return score


def score_training(predictions: pd.DataFrame, *, truth: pd.DataFrame) -> dict[str, float | int]:
    """Return the RMSE terms and scored minute counts of ``predictions`` against any truth frame.

    ``truth`` has the ``TRUTH_COLS`` indexed by minute start, e.g. from ``truth.training_truth``, for any pairs and
    periods; ``predictions`` has the ``VALUE_COLS`` on the same minutes. Naive indexes are taken to be UTC. Terms are
    computed as in ``score_submission``, for whichever terms have scored minutes; without LOS predictions only the
    power terms are scored. ``overall_score`` combines a full set. ``ValueError`` is raised for duplicated
    timestamps, a missing, non-finite or negative-LOS prediction on a scored minute, or no scored minute.
    """
    if DOWNSTREAM_POWER_COL not in predictions.columns:
        msg = f"predictions are missing the {DOWNSTREAM_POWER_COL} column"
        raise ValueError(msg)
    predictions = _utc_index(predictions.reindex(columns=list(VALUE_COLS)))
    truth = _utc_index(truth)
    if predictions[list(LOS_COLS)].isna().all(axis=None):
        truth = truth.assign(**dict.fromkeys(LOS_COLS, np.nan))
    for name, frame in (("predictions", predictions), ("truth", truth)):
        if frame.index.has_duplicates:
            msg = f"{name} have duplicated timestamps, e.g. {frame.index[frame.index.duplicated()][0]}"
            raise ValueError(msg)
    not_predicted = truth.index.difference(predictions.index)
    if len(not_predicted):
        msg = f"predictions are missing {len(not_predicted)} truth timestamps, e.g. {not_predicted[0]}"
        raise ValueError(msg)
    predictions = predictions[list(VALUE_COLS)].apply(pd.to_numeric, errors="coerce").reindex(truth.index)
    mask = scored_minutes(truth)
    finite = pd.DataFrame(np.isfinite(predictions.to_numpy(dtype=float)), index=truth.index, columns=VALUE_COLS)
    no_power = mask["power"] & ~finite[DOWNSTREAM_POWER_COL]
    no_los = mask["lidar"] & ~finite[list(LOS_COLS)].all(axis=1)
    if no_power.any() or no_los.any():
        msg = f"predictions are missing or not finite on {int((no_power | no_los).sum())} scored minutes"
        raise ValueError(msg)
    negative = mask["lidar"] & predictions[list(LOS_COLS)].lt(0).any(axis=1)
    if negative.any():
        msg = f"predictions have a negative LOS speed on {int(negative.sum())} scored minutes"
        raise ValueError(msg)
    terms = _score_terms(predictions, truth)
    if not terms:
        msg = "no scored minutes"
        raise ValueError(msg)
    return terms


def score_training_by(
    predictions: pd.DataFrame, *, truth: pd.DataFrame, by: pd.Series | np.ndarray | Sequence[Hashable]
) -> dict[Hashable, dict[str, float | int]]:
    """Return ``score_training`` for each group of ``truth``'s minutes, keyed by the group's label in ``by``.

    ``by`` labels every row of ``truth``: a Series on its index or a sequence of its length, e.g. a toggle-on flag or
    the month. Each group is scored on its own minutes alone, L-R blocks included. Unlabelled minutes and groups
    with no scored minute are left out; groups are in the order their labels first appear. ``ValueError`` is raised
    as in ``score_training``, for duplicated truth timestamps, or if no group has a scored minute.
    """
    if truth.index.has_duplicates:
        msg = f"truth have duplicated timestamps, e.g. {truth.index[truth.index.duplicated()][0]}"
        raise ValueError(msg)
    if isinstance(by, pd.Series):
        not_labelled = truth.index.difference(by.index)
        if len(not_labelled):
            msg = f"by is missing {len(not_labelled)} truth timestamps, e.g. {not_labelled[0]}"
            raise ValueError(msg)
        labels = by.reindex(truth.index)
    else:
        if len(by) != len(truth):
            msg = f"by has {len(by)} labels for {len(truth)} truth rows"
            raise ValueError(msg)
        labels = pd.Series(by, index=truth.index)
    scored = scored_minutes(truth)["power"]
    groups: dict[Hashable, dict[str, float | int]] = {}
    for label in labels[scored].dropna().unique().tolist():
        groups[label] = score_training(predictions, truth=truth.loc[labels.eq(label).to_numpy()])
    if not groups:
        msg = "no scored minutes"
        raise ValueError(msg)
    return groups


def score_training_10min(
    predictions: pd.DataFrame,
    *,
    truth_10min: pd.DataFrame,
    min_scored_minutes: int = MIN_UPSTREAM_SCORED_MINUTES_PER_10MIN,
) -> dict[str, float | int]:
    """Return an approximate power RMSE of 10-minute ``predictions`` against ``truth.training_truth_10min``.

    For a pair without 1 Hz downstream power, such as T07 -> T08. ``predictions`` has ``DOWNSTREAM_POWER_COL`` on
    ``truth_10min``'s index: 10-minute means of a model's minute predictions, say. A block is scored when at least
    ``min_scored_minutes`` of its minutes pass the upstream part of the scored-minute filter and the downstream
    turbine makes power. The error is as for a minute, (predicted - measured) / upstream power clipped to
    +/- ``MAX_ABS_POWER_ERROR``, on 10-minute means. It is not the challenge's power term: that is per minute and
    needs the downstream turbine's normal-operation flag, which 10-minute data does not give. The result has
    ``power_rmse_10min_<upstream>`` and ``power_blocks_10min_<upstream>``. ``ValueError`` is raised for more than
    one pair, duplicated timestamps, a missing or non-finite prediction on a scored block, or no scored block.
    """
    if DOWNSTREAM_POWER_COL not in predictions.columns:
        msg = f"predictions are missing the {DOWNSTREAM_POWER_COL} column"
        raise ValueError(msg)
    truth = _utc_index(truth_10min)
    predictions = _utc_index(predictions)
    for name, frame in (("predictions", predictions), ("truth_10min", truth)):
        if frame.index.has_duplicates:
            msg = f"{name} have duplicated timestamps, e.g. {frame.index[frame.index.duplicated()][0]}"
            raise ValueError(msg)
    pair_names = truth[PAIR_COL].unique().tolist()
    if len(pair_names) != 1:
        msg = f"truth_10min must hold one pair, got {pair_names}"
        raise ValueError(msg)
    predicted = pd.to_numeric(predictions[DOWNSTREAM_POWER_COL], errors="coerce").reindex(truth.index)
    scored = (
        truth[UPSTREAM_SCORED_MINUTES_COL].ge(min_scored_minutes)
        & truth[UPSTREAM_POWER_COL].gt(0)
        & truth[DOWNSTREAM_POWER_COL].gt(0)
    )
    if not scored.any():
        msg = "no scored blocks"
        raise ValueError(msg)
    not_finite = scored & ~np.isfinite(predicted.to_numpy(dtype=float))
    if not_finite.any():
        msg = f"predictions are missing or not finite on {int(not_finite.sum())} scored blocks"
        raise ValueError(msg)
    error = (predicted[scored] - truth.loc[scored, DOWNSTREAM_POWER_COL]) / truth.loc[scored, UPSTREAM_POWER_COL]
    upstream = PAIRS_BY_NAME[pair_names[0]].upstream
    return {
        f"power_rmse_10min_{upstream}": _rmse(error.clip(-MAX_ABS_POWER_ERROR, MAX_ABS_POWER_ERROR)),
        f"power_blocks_10min_{upstream}": int(scored.sum()),
    }


def _score_terms(predictions: pd.DataFrame, truth: pd.DataFrame) -> dict[str, float | int]:
    mask = scored_minutes(truth)
    upstream = truth[PAIR_COL].map({pair.name: pair.upstream for pair in PAIRS})
    terms: dict[str, float | int] = {}
    for wtg in UPSTREAM_WTGS:
        scored = mask["power"] & upstream.eq(wtg)
        if not scored.any():
            continue
        p, t = predictions.loc[scored], truth.loc[scored]
        error = (p[DOWNSTREAM_POWER_COL] - t[DOWNSTREAM_POWER_COL]) / t[UPSTREAM_POWER_COL]
        terms[f"power_rmse_{wtg}"] = _rmse(error.clip(-MAX_ABS_POWER_ERROR, MAX_ABS_POWER_ERROR))
        terms[f"power_minutes_{wtg}"] = int(scored.sum())
    p, t = lidar_block_means(predictions, truth=truth)
    if len(t):
        terms["lr_rmse_pct_points"] = _rmse(
            left_minus_right_pct(left=p[LEFT_LOS_COL], right=p[RIGHT_LOS_COL])
            - left_minus_right_pct(left=t[LEFT_LOS_COL], right=t[RIGHT_LOS_COL])
        )
        terms["lidar_minutes"] = int(t[LIDAR_MINUTES_COL].sum())
        terms["lidar_blocks"] = len(t)
    return terms


def lidar_block_means(predictions: pd.DataFrame, *, truth: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the predicted and measured LOS means over the LiDAR-scored minutes of each scored block.

    Blocks are ``LIDAR_BLOCK`` long from the UTC clock hour; a block is scored when it has at least
    ``MIN_LIDAR_MINUTES_PER_BLOCK`` minutes marked ``lidar`` by ``scored_minutes``. Both frames are indexed by
    UTC block start; the measured one also has ``LIDAR_MINUTES_COL``, the minutes averaged.
    """
    predictions = _utc_index(predictions)
    truth = _utc_index(truth)
    lidar = scored_minutes(truth)["lidar"]
    t = truth.loc[lidar, list(LOS_COLS)]
    p = predictions.loc[t.index, list(LOS_COLS)]
    block = pd.DatetimeIndex(t.index).floor(LIDAR_BLOCK)
    t_means = t.groupby(block).mean()
    t_means[LIDAR_MINUTES_COL] = t.groupby(block).size()
    t_means = t_means.loc[t_means[LIDAR_MINUTES_COL] >= MIN_LIDAR_MINUTES_PER_BLOCK]
    return p.groupby(block).mean().loc[t_means.index], t_means


def main() -> None:
    """Score the submission CSV and truth parquet given on the command line and print the result as JSON."""
    parser = argparse.ArgumentParser(description="Score a Wakes in the Wild submission.")
    parser.add_argument("submission", type=Path, help="submission CSV")
    parser.add_argument("truth", type=Path, help="truth parquet")
    args = parser.parse_args()
    result = score_submission(read_submission(args.submission), truth=read_parquet(args.truth))
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
