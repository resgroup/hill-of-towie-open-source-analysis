"""The Kaggle metric and solution file give the package scorer's score, on synthetic truth only."""

import doctest
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hot_open.wake_model_challenge import scoring
from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_NORMAL_COL,
    DOWNSTREAM_POWER_COL,
    LEFT_LOS_COL,
    PAIR_COL,
    PAIRS,
    RIGHT_LOS_COL,
    ROW_ID_COL,
    SCORING_PERIODS,
    SUBMISSION_COLS,
    TIMESTAMP_COL,
    TIMESTAMP_FORMAT,
    TRUTH_COLS,
    UPSTREAM_NORMAL_COL,
    UPSTREAM_POWER_COL,
    UPSTREAM_WD_COL,
    UPSTREAM_WS_COL,
    overall_score,
    score_submission,
    score_training,
    submission_pairs,
    validate_submission,
)
from scripts.wake_model_challenge_2026 import kaggle_metric
from scripts.wake_model_challenge_2026.kaggle_metric import ParticipantVisibleError, score
from scripts.wake_model_challenge_2026.make_kaggle_solution import (
    PRIVATE,
    PUBLIC,
    SOLUTION_COLS,
    USAGE_COL,
    period_usage,
    solution_df,
)

LIDAR_PAIR = "T03->T07"
# one period of each upstream turbine: T11, T07 and T03
PUBLIC_STARTS = [pd.Timestamp(text, tz="UTC") for text in ("2026-06-11 02:00", "2026-10-10 20:00", "2026-09-01 02:00")]


def _truth(seed: int = 0) -> pd.DataFrame:
    """Random truth on every submission minute, with unscored minutes and missing LOS values scattered through it."""
    rng = np.random.default_rng(seed)
    pairs = submission_pairs()
    n = len(pairs)
    lidar = pairs.eq(LIDAR_PAIR).to_numpy()
    truth = pd.DataFrame(
        {
            PAIR_COL: pairs,
            UPSTREAM_WD_COL: pairs.map({pair.name: sum(pair.wd_range_deg) / 2 for pair in PAIRS}),
            UPSTREAM_WS_COL: rng.uniform(5.0, 13.0, n),
            UPSTREAM_POWER_COL: rng.uniform(100.0, 2000.0, n),
            UPSTREAM_NORMAL_COL: rng.random(n) > 0.1,
            DOWNSTREAM_NORMAL_COL: rng.random(n) > 0.1,
            DOWNSTREAM_POWER_COL: rng.uniform(0.0, 3000.0, n),
            LEFT_LOS_COL: np.where(lidar & (rng.random(n) > 0.2), rng.uniform(4.0, 12.0, n), np.nan),
            RIGHT_LOS_COL: np.where(lidar & (rng.random(n) > 0.2), rng.uniform(4.0, 12.0, n), np.nan),
        },
        index=pairs.index,
    )[list(TRUTH_COLS)]
    truth.loc[truth.index[::50], DOWNSTREAM_POWER_COL] = np.nan
    return truth


def _predictions(seed: int = 1) -> pd.DataFrame:
    """Return a random valid submission as its CSV reads: ``timestamp_utc`` as text, no empty cell."""
    rng = np.random.default_rng(seed)
    pairs = submission_pairs()
    n = len(pairs)
    return pd.DataFrame(
        {
            ROW_ID_COL: np.arange(n),
            TIMESTAMP_COL: pd.DatetimeIndex(pairs.index).strftime(TIMESTAMP_FORMAT),
            PAIR_COL: pairs.to_numpy(),
            DOWNSTREAM_POWER_COL: rng.uniform(0.0, 2500.0, n),
            LEFT_LOS_COL: rng.uniform(4.0, 12.0, n),
            RIGHT_LOS_COL: rng.uniform(4.0, 12.0, n),
        }
    )


def _kaggle_score(solution: pd.DataFrame, submission: pd.DataFrame, usage: str | None = None) -> float:
    """Score as Kaggle does: the rows of one ``Usage`` (all rows if None), without the ``Usage`` column."""
    rows = solution if usage is None else solution[solution[USAGE_COL].eq(usage)]
    ids = rows[ROW_ID_COL]
    return score(
        rows.drop(columns=USAGE_COL).reset_index(drop=True),
        submission[submission[ROW_ID_COL].isin(ids)].reset_index(drop=True),
        ROW_ID_COL,
    )


def test_constants_match_the_package_scorer() -> None:
    """The metric is pasted into Kaggle without the package, so its copies of the constants must not drift."""
    assert {pair.name: pair.upstream for pair in PAIRS} == kaggle_metric.UPSTREAM_OF_PAIR
    assert scoring.UPSTREAM_WTGS == kaggle_metric.UPSTREAM_WTGS
    assert tuple(pair.name for pair in PAIRS if pair.lidar) == kaggle_metric.LIDAR_PAIRS
    for name in (
        "PAIR_COL",
        "DOWNSTREAM_POWER_COL",
        "LEFT_LOS_COL",
        "RIGHT_LOS_COL",
        "UPSTREAM_POWER_COL",
        "MAX_ABS_POWER_ERROR",
        "POWER_NORMALISER",
        "LR_NORMALISER_PCT",
        "POWER_WEIGHT",
        "LR_WEIGHT",
        "LIDAR_BLOCK",
        "MIN_LIDAR_MINUTES_PER_BLOCK",
    ):
        assert getattr(kaggle_metric, name) == getattr(scoring, name), name


def test_docstring_examples_run() -> None:
    """Kaggle runs the docstring examples when the metric notebook is saved."""
    assert doctest.testmod(kaggle_metric).failed == 0


def test_all_rows_score_as_the_package_scorer() -> None:
    """The solution file and the pasted metric must reproduce the published scorer on a full submission."""
    truth, submission = _truth(), _predictions()
    solution = solution_df(truth, public_period_starts=PUBLIC_STARTS)
    expected = score_submission(validate_submission(submission), truth=truth)["score"]
    assert expected > 0
    assert _kaggle_score(solution, submission) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("usage", [PUBLIC, PRIVATE])
def test_each_leaderboard_scores_its_own_periods_as_the_package_scorer(usage: str) -> None:
    """Kaggle scores the public and the private rows separately; each must be the score formula on its periods."""
    truth, submission = _truth(), _predictions()
    solution = solution_df(truth, public_period_starts=PUBLIC_STARTS)
    rows = period_usage(PUBLIC_STARTS).eq(usage).to_numpy()
    predictions = validate_submission(submission)[rows]
    expected = overall_score(score_training(predictions, truth=truth[rows]))
    assert _kaggle_score(solution, submission, usage) == pytest.approx(expected, rel=1e-12)


def test_row_order_of_the_submission_does_not_matter() -> None:
    """Rows are matched by row id, not by position."""
    solution = solution_df(_truth(), public_period_starts=PUBLIC_STARTS)
    submission = _predictions()
    shuffled = submission.sample(frac=1.0, random_state=0)
    assert _kaggle_score(solution, shuffled) == pytest.approx(_kaggle_score(solution, submission), rel=1e-12)


def test_los_values_outside_the_lidar_pair_are_ignored() -> None:
    """Only T03 -> T07 rows need valid LOS speeds, as in the package validator."""
    solution = solution_df(_truth(), public_period_starts=PUBLIC_STARTS)
    submission = _predictions()
    other = submission.copy()
    other.loc[other[PAIR_COL].ne(LIDAR_PAIR), [LEFT_LOS_COL, RIGHT_LOS_COL]] = [-1.0, np.nan]
    assert _kaggle_score(solution, other) == _kaggle_score(solution, submission)


@pytest.mark.parametrize(
    ("col", "pair", "bad", "match"),
    [
        (DOWNSTREAM_POWER_COL, "T11->T14", np.nan, "missing or not finite"),
        (DOWNSTREAM_POWER_COL, "T07->T08", np.inf, "missing or not finite"),
        (LEFT_LOS_COL, LIDAR_PAIR, np.nan, "LOS speed is missing"),
        (RIGHT_LOS_COL, LIDAR_PAIR, -0.1, "LOS speed is negative"),
        (PAIR_COL, "T07->T04", "T07->T08", "wrong pair"),
    ],
)
def test_an_invalid_submission_gets_a_participant_visible_error(
    col: str, pair: str, bad: float | str, match: str
) -> None:
    """A bad value must fail with a message the participant sees, not a silent NaN score."""
    solution = solution_df(_truth(), public_period_starts=PUBLIC_STARTS)
    submission = _predictions().astype({PAIR_COL: object})
    submission.loc[np.flatnonzero(submission[PAIR_COL].eq(pair))[0], col] = bad
    with pytest.raises(ParticipantVisibleError, match=match):
        _kaggle_score(solution, submission)


def test_a_missing_column_or_row_gets_a_participant_visible_error() -> None:
    """A wrong-shaped file must fail with a message the participant sees."""
    solution = solution_df(_truth(), public_period_starts=PUBLIC_STARTS)
    submission = _predictions()
    for col in (LEFT_LOS_COL, TIMESTAMP_COL):
        with pytest.raises(ParticipantVisibleError, match="missing columns"):
            score(solution.drop(columns=USAGE_COL), submission.drop(columns=col), ROW_ID_COL)
    with pytest.raises(ParticipantVisibleError, match="missing 1 rows"):
        score(solution.drop(columns=USAGE_COL), submission.iloc[1:], ROW_ID_COL)


def test_an_extra_or_repeated_row_gets_a_participant_visible_error() -> None:
    """Rows beyond the sample submission's must fail, not be dropped and the rest scored."""
    solution = solution_df(_truth(), public_period_starts=PUBLIC_STARTS).drop(columns=USAGE_COL)
    submission = _predictions()
    extra = submission.iloc[[-1]].assign(**{ROW_ID_COL: int(submission[ROW_ID_COL].max()) + 1})
    with pytest.raises(ParticipantVisibleError, match="1 rows that are not in the sample submission"):
        score(solution, pd.concat([submission, extra]), ROW_ID_COL)
    with pytest.raises(ParticipantVisibleError, match="duplicated"):
        score(solution, pd.concat([submission, submission.iloc[[0]]]), ROW_ID_COL)


def test_a_timestamp_that_is_not_its_row_ids_gets_a_participant_visible_error() -> None:
    """Rows are matched by row id, so a file whose values are shifted against their row ids must be refused."""
    solution = solution_df(_truth(), public_period_starts=PUBLIC_STARTS)
    submission = _predictions()
    submission[TIMESTAMP_COL] = np.roll(submission[TIMESTAMP_COL].to_numpy(), 1)
    with pytest.raises(ParticipantVisibleError, match=f"whose {TIMESTAMP_COL} is not"):
        _kaggle_score(solution, submission)


def test_timestamps_read_as_datetimes_score_the_same() -> None:
    """Kaggle may read the solution's and submission's ``timestamp_utc`` as datetimes rather than text."""
    solution = solution_df(_truth(), public_period_starts=PUBLIC_STARTS)
    submission = _predictions()
    as_text = _kaggle_score(solution, submission)
    solution[TIMESTAMP_COL] = pd.to_datetime(solution[TIMESTAMP_COL]).dt.tz_localize(None)
    submission[TIMESTAMP_COL] = pd.to_datetime(submission[TIMESTAMP_COL])
    assert _kaggle_score(solution, submission) == as_text


def test_solution_has_the_submission_rows_and_no_empty_cell() -> None:
    """Kaggle needs the solution to have the submission's rows and columns, and no empty cell."""
    solution = solution_df(_truth(), public_period_starts=PUBLIC_STARTS)
    assert tuple(solution.columns) == SOLUTION_COLS
    assert tuple(solution.columns[: len(SUBMISSION_COLS)]) == SUBMISSION_COLS
    assert solution[TIMESTAMP_COL].tolist() == _predictions()[TIMESTAMP_COL].tolist()
    assert solution[ROW_ID_COL].tolist() == list(range(len(solution)))
    assert not solution.isna().any(axis=None)
    assert set(solution[USAGE_COL]) == {PUBLIC, PRIVATE}


def test_usage_is_public_for_whole_named_periods_only() -> None:
    """A period split between the leaderboards would let the public one tune a model to the private one."""
    usage = period_usage(PUBLIC_STARTS)
    for start, end_excl, _ in SCORING_PERIODS:
        in_period = usage[(usage.index >= start) & (usage.index < end_excl)]
        assert in_period.eq(in_period.iloc[0]).all()
        assert (in_period.iloc[0] == PUBLIC) == (start in PUBLIC_STARTS)


def test_usage_rejects_a_time_that_starts_no_period() -> None:
    """A mistyped period start must not silently leave that period private."""
    with pytest.raises(ValueError, match="not the start of a scoring period"):
        period_usage([pd.Timestamp("2026-09-01 02:01", tz="UTC")])


def test_solution_is_refused_when_a_leaderboard_lacks_a_term() -> None:
    """With only a T03 period public, the public leaderboard has no T11 or T07 minutes to score."""
    with pytest.raises(ValueError, match="Public rows cannot be scored"):
        solution_df(_truth(), public_period_starts=[pd.Timestamp("2026-09-01 02:00", tz="UTC")])


def test_solution_survives_a_csv_round_trip(tmp_path: Path) -> None:
    """The file Kaggle reads back must score as the frame that was written."""
    truth, submission = _truth(), _predictions()
    solution = solution_df(truth, public_period_starts=PUBLIC_STARTS)
    path = tmp_path / "solution.csv"
    solution.to_csv(path, index=False, lineterminator="\n")
    expected = score_submission(validate_submission(submission), truth=truth)["score"]
    assert _kaggle_score(pd.read_csv(path), submission) == pytest.approx(expected, rel=1e-9)


def test_row_ids_match_as_integers() -> None:
    """A row id written as 7.0 or "7" is the same row; one that is not an integer is refused."""
    solution = solution_df(_truth(), public_period_starts=PUBLIC_STARTS).drop(columns=USAGE_COL)
    submission = _predictions()
    as_float = submission.astype({ROW_ID_COL: float})
    as_text = submission.astype({ROW_ID_COL: str})
    expected = score(solution, submission, ROW_ID_COL)
    assert score(solution, as_float, ROW_ID_COL) == score(solution, as_text, ROW_ID_COL) == expected
    as_float.loc[as_float.index[0], ROW_ID_COL] = 0.5
    with pytest.raises(ParticipantVisibleError, match="must be an integer"):
        score(solution, as_float, ROW_ID_COL)
