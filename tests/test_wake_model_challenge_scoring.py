from datetime import timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_NORMAL_COL,
    DOWNSTREAM_POWER_COL,
    LEFT_LOS_COL,
    LOS_COLS,
    LR_NORMALISER_PCT,
    MAX_ABS_POWER_ERROR,
    MIN_LIDAR_MINUTES_PER_BLOCK,
    PAIR_COL,
    PAIRS,
    PAIRS_BY_NAME,
    POWER_NORMALISER,
    RIGHT_LOS_COL,
    ROW_ID_COL,
    SCORING_PERIODS,
    SUBMISSION_COLS,
    TEMPLATE_PATH,
    TIMESTAMP_COL,
    TRUTH_COLS,
    UPSTREAM_NORMAL_COL,
    UPSTREAM_POWER_COL,
    UPSTREAM_POWER_RANGE_KW,
    UPSTREAM_SCORED_MINUTES_COL,
    UPSTREAM_WD_COL,
    UPSTREAM_WS_COL,
    UPSTREAM_WTGS,
    VALUE_COLS,
    lidar_block_means,
    overall_score,
    read_submission,
    score_submission,
    score_training,
    score_training_10min,
    score_training_by,
    scored_minutes,
    submission_pairs,
    submission_row_ids,
    submission_template,
    submission_timestamps,
    validate_submission,
    write_submission,
    write_submission_template,
)

N_MINUTES = 2910
LIDAR_PAIR = "T03->T07"
BST = timezone(timedelta(hours=1))
NEPAL = timezone(timedelta(hours=5, minutes=45))


def _truth() -> pd.DataFrame:
    """Every minute scored: mid-window direction, both turbines normal, T03 -> T07 L-R of +20 % (L 11, R 9)."""
    pairs = submission_pairs()
    mid_wd = pairs.map({pair.name: sum(pair.wd_range_deg) / 2 for pair in PAIRS})
    lidar = pairs.eq(LIDAR_PAIR)
    return pd.DataFrame(
        {
            PAIR_COL: pairs,
            UPSTREAM_WD_COL: mid_wd,
            UPSTREAM_WS_COL: 9.0,
            UPSTREAM_POWER_COL: 1000.0,
            UPSTREAM_NORMAL_COL: True,
            DOWNSTREAM_NORMAL_COL: True,
            DOWNSTREAM_POWER_COL: 700.0,
            LEFT_LOS_COL: np.where(lidar, 11.0, np.nan),
            RIGHT_LOS_COL: np.where(lidar, 9.0, np.nan),
        },
        index=pairs.index,
    )[list(TRUTH_COLS)]


def _submission_csv_df(values: pd.DataFrame) -> pd.DataFrame:
    with_ids = values.assign(**{ROW_ID_COL: submission_row_ids().reindex(values.index).to_numpy()})
    return with_ids.reset_index(names=TIMESTAMP_COL).assign(
        **{TIMESTAMP_COL: lambda df: df[TIMESTAMP_COL].dt.strftime("%Y-%m-%dT%H:%M:%SZ")}
    )


def _values(truth: pd.DataFrame) -> pd.DataFrame:
    return truth[[PAIR_COL, *VALUE_COLS]].copy()


def _perfect_submission() -> pd.DataFrame:
    return _submission_csv_df(_values(_truth()))


def _row(sub: pd.DataFrame, pair: str, n: int = 0) -> int:
    return int(np.flatnonzero(sub[PAIR_COL].eq(pair))[n])


def test_pairs_cover_three_upstream_turbines_and_four_downstream_turbines() -> None:
    """T03 -> T07 carries the LiDAR term; T07 steers for both T08 and T04."""
    assert UPSTREAM_WTGS == ("T03", "T11", "T07")
    assert {pair.downstream for pair in PAIRS} == {"T07", "T14", "T08", "T04"}
    assert [pair.name for pair in PAIRS if pair.lidar] == [LIDAR_PAIR]
    assert {name: len(PAIRS_BY_NAME[name].periods) for name in PAIRS_BY_NAME} == {
        "T03->T07": 4,
        "T11->T14": 3,
        "T07->T08": 1,
        "T07->T04": 2,
    }


def test_scored_windows_are_fifteen_degrees_either_side_of_the_bearing() -> None:
    """The scored wind direction windows are geometric: the pair's bearing +/- 15 degrees, as published."""
    assert {pair.name: pair.wd_range_deg for pair in PAIRS} == {
        "T03->T07": (194.0, 224.0),
        "T11->T14": (223.0, 253.0),
        "T07->T08": (261.0, 291.0),
        "T07->T04": (312.0, 342.0),
    }


def test_template_timestamps_are_every_minute_start_of_every_period_end_exclusive() -> None:
    """2,910 minute starts in time order; each period starts on its start and stops a minute before its end."""
    timestamps = submission_timestamps()
    pairs = submission_pairs()

    assert len(timestamps) == N_MINUTES
    assert timestamps.is_unique
    assert timestamps.is_monotonic_increasing
    assert str(timestamps.tz) == "UTC"
    assert (timestamps.second == 0).all()
    for start, end_excl, name in SCORING_PERIODS:
        assert start in timestamps
        assert end_excl not in timestamps
        assert end_excl - pd.Timedelta(minutes=1) in timestamps
        assert (pairs[(pairs.index >= start) & (pairs.index < end_excl)] == name).all()
    assert pairs.value_counts().to_dict() == {"T11->T14": 960, "T03->T07": 1020, "T07->T04": 690, "T07->T08": 240}


def test_committed_template_matches_submission_timestamps(tmp_path: Path) -> None:
    """The committed blank template is what ``write_submission_template`` writes, so it can't drift."""
    regenerated = tmp_path / "template.csv"
    write_submission_template(regenerated)

    assert TEMPLATE_PATH.read_bytes() == regenerated.read_bytes()
    template = pd.read_csv(TEMPLATE_PATH)
    assert list(template.columns) == list(SUBMISSION_COLS)
    assert template.loc[0, TIMESTAMP_COL] == "2026-06-11T02:00:00Z"
    assert template.loc[0, PAIR_COL] == "T11->T14"
    assert template[list(VALUE_COLS)].isna().all().all()
    assert template[ROW_ID_COL].tolist() == list(range(N_MINUTES))
    assert submission_template().shape == (N_MINUTES, 5)


def test_read_submission_round_trips_a_csv(tmp_path: Path) -> None:
    """Rows may come in any order; the values come back in template order."""
    path = tmp_path / "submission.csv"
    _perfect_submission().sample(frac=1, random_state=0).to_csv(path, index=False)

    values = read_submission(path)

    assert values.index.equals(submission_timestamps())
    pd.testing.assert_frame_equal(values, _values(_truth()), check_names=False)


def test_rejects_missing_duplicated_or_extra_timestamps() -> None:
    """The submission must have exactly the template timestamps, once each."""
    sub = _perfect_submission()
    with pytest.raises(ValueError, match="missing timestamps"):
        validate_submission(sub.drop(index=5))
    with pytest.raises(ValueError, match="duplicated"):
        validate_submission(pd.concat([sub, sub.iloc[[5]]]))
    extra = sub.iloc[[0]].assign(**{TIMESTAMP_COL: "2026-09-01T04:30:00Z"})
    with pytest.raises(ValueError, match="1 extra"):
        validate_submission(pd.concat([sub, extra]))


@pytest.mark.parametrize("col", SUBMISSION_COLS)
def test_rejects_a_missing_column(col: str) -> None:
    """Each submission column, the timestamp and pair included, is required."""
    with pytest.raises(ValueError, match="missing columns"):
        validate_submission(_perfect_submission().drop(columns=col))


def test_rejects_a_wrong_row_id() -> None:
    """Kaggle matches rows by row id, so a row id that is not the template's for its timestamp is caught."""
    sub = _perfect_submission()
    sub.loc[_row(sub, "T07->T04"), ROW_ID_COL] = 0
    with pytest.raises(ValueError, match="wrong row_id"):
        validate_submission(sub)


def test_rejects_a_wrong_pair() -> None:
    """The pair column must match the template, so a shifted or mislabelled row is caught."""
    sub = _perfect_submission()
    sub.loc[_row(sub, "T11->T14"), PAIR_COL] = "T07->T08"
    with pytest.raises(ValueError, match="wrong pair"):
        validate_submission(sub)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, "fast"])
@pytest.mark.parametrize("pair", [pair.name for pair in PAIRS])
def test_rejects_non_finite_downstream_power(pair: str, bad: float | str) -> None:
    """Every row's downstream power must be predicted, even minutes that won't be scored."""
    sub = _perfect_submission().astype({DOWNSTREAM_POWER_COL: object})
    sub.loc[_row(sub, pair, 7), DOWNSTREAM_POWER_COL] = bad
    with pytest.raises(ValueError, match="non-finite"):
        validate_submission(sub)


@pytest.mark.parametrize("bad", [np.nan, np.inf, "fast"])
@pytest.mark.parametrize("col", LOS_COLS)
def test_rejects_non_finite_los_in_the_lidar_pair(col: str, bad: float | str) -> None:
    """Every T03 -> T07 row must have both LOS speeds."""
    sub = _perfect_submission().astype({col: object})
    sub.loc[_row(sub, LIDAR_PAIR, 7), col] = bad
    with pytest.raises(ValueError, match="non-finite"):
        validate_submission(sub)


def test_los_is_ignored_outside_the_lidar_pair() -> None:
    """Other pairs' LOS columns may be blank, or anything, and come back as NaN."""
    sub = _perfect_submission().astype({LEFT_LOS_COL: object, RIGHT_LOS_COL: object})
    other = sub[PAIR_COL].ne(LIDAR_PAIR)
    sub.loc[other, LEFT_LOS_COL] = "n/a"
    sub.loc[other, RIGHT_LOS_COL] = -5.0

    values = validate_submission(sub)

    assert values.loc[values[PAIR_COL].ne(LIDAR_PAIR), list(LOS_COLS)].isna().all().all()
    assert values.loc[values[PAIR_COL].eq(LIDAR_PAIR), list(LOS_COLS)].notna().all().all()


@pytest.mark.parametrize("col", LOS_COLS)
def test_rejects_a_negative_los_speed(col: str) -> None:
    """The ZXTM reports LOS speed magnitudes, so a negative one is not a valid prediction."""
    sub = _perfect_submission()
    sub.loc[_row(sub, LIDAR_PAIR, 3), col] = -0.1
    with pytest.raises(ValueError, match="negative LOS speed"):
        validate_submission(sub)


def test_zero_los_speeds_are_accepted_and_scored_without_dividing_by_zero() -> None:
    """Calm is physically possible: both LOS zero gives L-R 0, scored against the measured +20 %."""
    sub = _perfect_submission()
    sub.loc[sub[PAIR_COL].eq(LIDAR_PAIR), list(LOS_COLS)] = 0.0

    result = score_submission(validate_submission(sub), truth=_truth())

    assert result["lr_rmse_pct_points"] == pytest.approx(20.0)
    assert np.isfinite(result["score"])


def test_measured_zero_los_speeds_do_not_divide_by_zero() -> None:
    """The truth gets the same protection: both measured LOS zero gives a measured L-R of 0."""
    truth = _truth()
    truth.loc[truth[PAIR_COL].eq(LIDAR_PAIR), list(LOS_COLS)] = 0.0

    result = score_submission(validate_submission(_perfect_submission()), truth=truth)

    assert result["lr_rmse_pct_points"] == pytest.approx(20.0)


def _one_minute_truth(pair: str) -> pd.DataFrame:
    truth = _truth()
    return truth.loc[truth[PAIR_COL].eq(pair)].iloc[[0]].copy()


def _edge_cases() -> list[tuple[str, str, object, bool]]:
    cases = []
    for pair in PAIRS:
        lo, hi = pair.wd_range_deg
        cases += [
            (pair.name, UPSTREAM_WD_COL, lo, True),
            (pair.name, UPSTREAM_WD_COL, lo - 1e-6, False),
            (pair.name, UPSTREAM_WD_COL, hi - 1e-6, True),
            (pair.name, UPSTREAM_WD_COL, hi, False),
        ]
    return [
        *cases,
        (LIDAR_PAIR, UPSTREAM_WD_COL, np.nan, False),
        (LIDAR_PAIR, UPSTREAM_POWER_COL, UPSTREAM_POWER_RANGE_KW[0], True),
        (LIDAR_PAIR, UPSTREAM_POWER_COL, UPSTREAM_POWER_RANGE_KW[0] - 1e-6, False),
        (LIDAR_PAIR, UPSTREAM_POWER_COL, UPSTREAM_POWER_RANGE_KW[1] - 1e-6, True),
        (LIDAR_PAIR, UPSTREAM_POWER_COL, UPSTREAM_POWER_RANGE_KW[1], False),
        (LIDAR_PAIR, UPSTREAM_POWER_COL, np.nan, False),
        (LIDAR_PAIR, UPSTREAM_WS_COL, 3.0, True),
        (LIDAR_PAIR, UPSTREAM_WS_COL, np.nan, True),
        (LIDAR_PAIR, UPSTREAM_NORMAL_COL, False, False),
        (LIDAR_PAIR, UPSTREAM_NORMAL_COL, pd.NA, False),
        (LIDAR_PAIR, DOWNSTREAM_NORMAL_COL, False, False),
        (LIDAR_PAIR, DOWNSTREAM_NORMAL_COL, pd.NA, False),
        (LIDAR_PAIR, DOWNSTREAM_POWER_COL, np.nan, False),
    ]


@pytest.mark.parametrize(("pair", "col", "value", "scored"), _edge_cases())
def test_scored_minutes_window_edges(pair: str, col: str, value: object, *, scored: bool) -> None:
    """Direction (per pair) and upstream power windows are [lo, hi); the upstream wind speed is not used.

    Missing values never count.
    """
    truth = _one_minute_truth(pair)
    truth[col] = pd.Series([value], index=truth.index, dtype="boolean" if "normal" in col else float)

    mask = scored_minutes(truth)

    assert mask["power"].iloc[0] == scored
    assert mask["lidar"].iloc[0] == (scored and pair == LIDAR_PAIR)


def test_direction_windows_are_per_pair() -> None:
    """A direction inside one pair's window is outside the others'."""
    truth = _truth()
    truth[UPSTREAM_WD_COL] = 214.0

    mask = scored_minutes(truth)

    assert mask["power"].groupby(truth[PAIR_COL]).all().to_dict() == {
        "T03->T07": True,
        "T07->T04": False,
        "T07->T08": False,
        "T11->T14": False,
    }


@pytest.mark.parametrize("col", LOS_COLS)
def test_lidar_term_needs_both_measured_los(col: str) -> None:
    """A minute missing either measured LOS still counts for power but not for L-R."""
    truth = _one_minute_truth(LIDAR_PAIR)
    truth[col] = np.nan

    mask = scored_minutes(truth)

    assert mask["power"].iloc[0]
    assert not mask["lidar"].iloc[0]


def test_perfect_submission_scores_zero() -> None:
    """Submitting the truth scores 0 with every minute scored."""
    result = score_submission(validate_submission(_perfect_submission()), truth=_truth())

    assert result == {
        "score": 0.0,
        "power_rmse_T03": 0.0,
        "power_minutes_T03": 1020,
        "power_rmse_T11": 0.0,
        "power_minutes_T11": 960,
        "power_rmse_T07": 0.0,
        "power_minutes_T07": 930,
        "lr_rmse_pct_points": 0.0,
        "lidar_minutes": 1020,
        "lidar_blocks": 102,
    }


def _l_r_values(lr_pct: float, *, mean: float = 10.0) -> tuple[float, float]:
    """Return (L, R) with mean ``mean`` and 100 (L - R) / mean = ``lr_pct``."""
    half_diff = lr_pct * mean / 200
    return mean + half_diff, mean - half_diff


def test_no_steering_sized_errors_score_one() -> None:
    """A power error of the power normaliser and an L-R error of the L-R normaliser every minute score 1."""
    truth = _truth()
    values = _values(truth)
    values[DOWNSTREAM_POWER_COL] += POWER_NORMALISER * truth[UPSTREAM_POWER_COL]
    lidar = values[PAIR_COL].eq(LIDAR_PAIR)
    left, right = _l_r_values(20.0 - LR_NORMALISER_PCT)
    values.loc[lidar, LEFT_LOS_COL], values.loc[lidar, RIGHT_LOS_COL] = left, right

    result = score_submission(validate_submission(_submission_csv_df(values)), truth=truth)

    for wtg in UPSTREAM_WTGS:
        assert result[f"power_rmse_{wtg}"] == pytest.approx(POWER_NORMALISER)
    assert result["lr_rmse_pct_points"] == pytest.approx(LR_NORMALISER_PCT)
    assert result["score"] == pytest.approx(1.0)


@pytest.mark.parametrize("wtg", ["T03", "T11", "T07"])
def test_each_upstream_turbine_power_term_weighs_a_quarter(wtg: str) -> None:
    """An error of the normaliser in one upstream turbine's minutes only scores 0.25."""
    truth = _truth()
    values = _values(truth)
    upstream = truth[PAIR_COL].map({pair.name: pair.upstream for pair in PAIRS})
    values.loc[upstream.eq(wtg), DOWNSTREAM_POWER_COL] += POWER_NORMALISER * 1000.0

    result = score_submission(validate_submission(_submission_csv_df(values)), truth=truth)

    assert result["score"] == pytest.approx(0.25)
    assert result[f"power_rmse_{wtg}"] == pytest.approx(POWER_NORMALISER)


def test_lr_term_weighs_a_quarter() -> None:
    """An L-R error of the normaliser in every T03 -> T07 minute only scores 0.25."""
    truth = _truth()
    values = _values(truth)
    lidar = values[PAIR_COL].eq(LIDAR_PAIR)
    left, right = _l_r_values(20.0 + LR_NORMALISER_PCT)
    values.loc[lidar, LEFT_LOS_COL], values.loc[lidar, RIGHT_LOS_COL] = left, right

    result = score_submission(validate_submission(_submission_csv_df(values)), truth=truth)

    assert result["score"] == pytest.approx(0.25)


def test_t07_term_pools_both_of_its_downstream_turbines() -> None:
    """T07 -> T08 and T07 -> T04 minutes share one RMSE, so each minute weighs the same whichever turbine it is."""
    truth = _truth()
    values = _values(truth)
    values.loc[values[PAIR_COL].eq("T07->T08"), DOWNSTREAM_POWER_COL] += 100.0

    result = score_submission(validate_submission(_submission_csv_df(values)), truth=truth)

    assert result["power_minutes_T07"] == 930
    assert result["power_rmse_T07"] == pytest.approx(np.sqrt(240 / 930) * 0.1)


def test_unscored_minutes_do_not_count() -> None:
    """Minutes outside the upstream power range, or missing LOS, don't count however wrong the prediction."""
    truth = _truth()
    lidar = truth[PAIR_COL].eq(LIDAR_PAIR)
    unscored = truth.index[~lidar][::2]
    truth.loc[unscored, UPSTREAM_POWER_COL] = 100.0
    lidar_rows = truth.index[lidar]
    truth.loc[lidar_rows[1::10], UPSTREAM_POWER_COL] = 100.0
    truth.loc[lidar_rows[2::10], list(LOS_COLS)] = np.nan
    values = _values(truth)
    values.loc[unscored, DOWNSTREAM_POWER_COL] = 1e6
    values.loc[lidar_rows[1::10], [DOWNSTREAM_POWER_COL, *LOS_COLS]] = [1e6, 10.0, 10.0]
    values.loc[lidar_rows[2::10], list(LOS_COLS)] = 10.0

    result = score_submission(validate_submission(_submission_csv_df(values)), truth=truth)

    assert result["score"] == pytest.approx(0.0)
    assert result["power_minutes_T11"] + result["power_minutes_T07"] == (N_MINUTES - 1020) // 2
    assert result["power_minutes_T03"] == 1020 - 102
    assert result["lidar_minutes"] == 1020 - 2 * 102
    assert result["lidar_blocks"] == 102


def _lidar_block_truth(n_minutes: int = 10) -> pd.DataFrame:
    """Ten T03 -> T07 minutes, one 10-minute block, measured L 11 and R 9 (L-R +20 %)."""
    return _training_truth().iloc[:n_minutes]


def test_lr_is_scored_on_block_means_of_l_and_r() -> None:
    """Per-minute L-R errors that average out over the block score 0: L and R are averaged before L-R."""
    truth = _lidar_block_truth()
    predictions = _training_predictions(truth)
    predictions[LEFT_LOS_COL] = np.tile([10.0, 12.0], 5)
    predictions[RIGHT_LOS_COL] = np.tile([10.0, 8.0], 5)

    terms = score_training(predictions, truth=truth)

    assert terms["lr_rmse_pct_points"] == pytest.approx(0.0)
    assert terms["lidar_blocks"] == 1


def test_lr_block_averages_only_its_lidar_scored_minutes() -> None:
    """A wrong prediction in a block's unscored minute leaves the block's L-R error unchanged."""
    truth = _lidar_block_truth()
    truth.loc[truth.index[0], UPSTREAM_POWER_COL] = 100.0
    truth.loc[truth.index[1], RIGHT_LOS_COL] = np.nan
    predictions = _training_predictions(truth)
    predictions[[LEFT_LOS_COL, RIGHT_LOS_COL]] = [11.0, 9.0]
    predictions.loc[truth.index[:2], [LEFT_LOS_COL, RIGHT_LOS_COL]] = [1.0, 20.0]

    terms = score_training(predictions, truth=truth)

    assert terms["lr_rmse_pct_points"] == pytest.approx(0.0)
    assert terms["lidar_minutes"] == 8


@pytest.mark.parametrize(
    ("n_scored", "blocks"), [(MIN_LIDAR_MINUTES_PER_BLOCK, 1), (MIN_LIDAR_MINUTES_PER_BLOCK - 1, 0)]
)
def test_lr_block_needs_enough_lidar_scored_minutes(n_scored: int, blocks: int) -> None:
    """A block with fewer than the minimum LiDAR-scored minutes has no L-R term, though its minutes score power."""
    truth = _lidar_block_truth()
    truth.loc[truth.index[n_scored:], list(LOS_COLS)] = np.nan

    terms = score_training(_training_predictions(truth), truth=truth)

    assert terms["power_minutes_T03"] == len(truth)
    assert terms.get("lidar_blocks", 0) == blocks


def test_lidar_block_means_match_predictions_by_timestamp_not_row_order() -> None:
    """Perfect predictions in reverse order still give each block the measured means."""
    index = pd.date_range("2026-02-20 00:00", periods=20, freq="1min", tz="UTC", name=TIMESTAMP_COL)
    truth = pd.concat([_training_truth()] * 2).set_axis(index)
    truth.loc[index[10:], [LEFT_LOS_COL, RIGHT_LOS_COL]] = [8.0, 12.0]

    predicted, measured = lidar_block_means(truth[list(VALUE_COLS)].iloc[::-1], truth=truth)

    pd.testing.assert_frame_equal(predicted, measured[list(LOS_COLS)])


def test_lr_blocks_start_on_the_clock_ten_minutes() -> None:
    """Ten minutes from 00:05 fall in two blocks of five, not one block starting at 00:05."""
    index = pd.date_range("2026-02-20 00:05", periods=10, freq="1min", tz="UTC", name=TIMESTAMP_COL)
    truth = _lidar_block_truth().set_axis(index)
    predictions = _training_predictions(truth)
    predictions.loc[index[:5], [LEFT_LOS_COL, RIGHT_LOS_COL]] = [11.0, 9.0]

    terms = score_training(predictions, truth=truth)

    assert terms["lidar_blocks"] == 2
    assert terms["lr_rmse_pct_points"] == pytest.approx(np.sqrt(20.0**2 / 2))


def test_power_error_is_relative_to_measured_upstream_power() -> None:
    """A 100 kW error counts twice as much when the upstream turbine makes 500 kW as when it makes 1000 kW."""
    truth = _truth()
    t11 = truth.index[truth[PAIR_COL].eq("T11->T14")]
    truth.loc[t11[: len(t11) // 2], UPSTREAM_POWER_COL] = 500.0
    values = _values(truth)
    values[DOWNSTREAM_POWER_COL] += 100.0

    result = score_submission(validate_submission(_submission_csv_df(values)), truth=truth)

    assert result["power_rmse_T11"] == pytest.approx(np.sqrt((0.2**2 + 0.1**2) / 2))
    assert result["power_rmse_T03"] == pytest.approx(0.1)


@pytest.mark.parametrize("sign", [1, -1])
def test_power_error_is_capped_at_the_upstream_turbines_whole_output(sign: int) -> None:
    """A minute the downstream turbine out-produces the upstream one many times over must not decide the score."""
    truth = _truth()
    t11 = truth.index[truth[PAIR_COL].eq("T11->T14")]
    values = _values(truth)
    values.loc[t11[0], DOWNSTREAM_POWER_COL] += sign * 5000.0  # an error of 5 before the cap
    values.loc[t11[1], DOWNSTREAM_POWER_COL] += sign * 500.0  # 0.5: under the cap, unchanged

    result = score_submission(validate_submission(_submission_csv_df(values)), truth=truth)

    assert MAX_ABS_POWER_ERROR == 1.0
    assert result["power_rmse_T11"] == pytest.approx(np.sqrt((1.0**2 + 0.5**2) / len(t11)))
    assert result["power_rmse_T03"] == 0.0


def test_power_error_cap_applies_to_training_scores_too() -> None:
    """Training scores must be capped as the real score is, or they would not be comparable."""
    truth = _training_truth()
    predictions = _training_predictions(truth)
    predictions.loc[truth.index[0], DOWNSTREAM_POWER_COL] = 700.0 + 3000.0

    terms = score_training(predictions, truth=truth)

    assert terms["power_rmse_T03"] == pytest.approx(np.sqrt((1.0**2 + 9 * 0.1**2) / 10))


def test_lr_error_is_not_capped() -> None:
    """Only the power error is capped; a large L-R error counts in full."""
    truth = _training_truth()
    predictions = _training_predictions(truth).assign(**{LEFT_LOS_COL: 1.0, RIGHT_LOS_COL: 19.0})

    terms = score_training(predictions, truth=truth)

    assert terms["lr_rmse_pct_points"] == pytest.approx(180.0 + 20.0)


def test_overall_score_is_the_score_of_score_submission() -> None:
    """There is one formula: the helper on the terms must give the score the scorer reports."""
    truth = _truth()
    values = _values(truth)
    values[DOWNSTREAM_POWER_COL] += 100.0
    values[LEFT_LOS_COL] += 1.0
    result = score_submission(validate_submission(_submission_csv_df(values)), truth=truth)
    terms = {name: value for name, value in result.items() if name != "score"}

    assert overall_score(terms) == result["score"]
    assert result["score"] == pytest.approx(
        0.25 * 3 * 0.1 / POWER_NORMALISER + 0.25 * result["lr_rmse_pct_points"] / LR_NORMALISER_PCT
    )


@pytest.mark.parametrize(
    ("missing", "message"), [("power_rmse_T11", "no scored power minutes for T11"), ("lr_rmse_pct_points", "LiDAR")]
)
def test_overall_score_names_a_missing_term(missing: str, message: str) -> None:
    """A training period rarely has all four terms; the error must say which one is not there."""
    terms = {"power_rmse_T03": 0.1, "power_rmse_T11": 0.1, "power_rmse_T07": 0.1, "lr_rmse_pct_points": 10.0}
    del terms[missing]

    with pytest.raises(ValueError, match=message):
        overall_score(terms)


@pytest.mark.parametrize("as_series", [True, False])
def test_score_training_by_scores_each_group_on_its_own_minutes(*, as_series: bool) -> None:
    """A toggle split must give what scoring each subset separately gives, block rule included."""
    truth = _training_truth()
    predictions = _training_predictions(truth)
    predictions.loc[truth.index[:6], DOWNSTREAM_POWER_COL] = 900.0
    toggle_on = pd.Series([True] * 6 + [False] * 4, index=truth.index)

    groups = score_training_by(predictions, truth=truth, by=toggle_on if as_series else toggle_on.to_numpy())

    assert groups == {
        True: score_training(predictions[toggle_on], truth=truth[toggle_on]),
        False: score_training(predictions[~toggle_on], truth=truth[~toggle_on]),
    }
    assert groups[True]["power_rmse_T03"] == pytest.approx(0.2)
    assert groups[True]["lidar_blocks"] == 1
    assert groups[False] == {"power_rmse_T03": pytest.approx(0.1), "power_minutes_T03": 4}  # too few for a block


def test_score_training_by_leaves_out_unlabelled_minutes_and_groups_with_nothing_scored() -> None:
    """A label may be missing, and a group may have no scored minute; neither is an error."""
    truth = _training_truth()
    truth.loc[truth.index[8:], UPSTREAM_NORMAL_COL] = False
    labels = pd.Series(["a"] * 4 + [None] * 4 + ["b"] * 2, index=truth.index)

    groups = score_training_by(_training_predictions(truth), truth=truth, by=labels)

    assert list(groups) == ["a"]
    assert groups["a"]["power_minutes_T03"] == 4


def test_score_training_by_takes_labels_of_different_types_in_first_seen_order() -> None:
    """Labels need not be orderable against each other."""
    truth = _training_truth()
    labels = pd.Series(["on"] * 4 + [1] * 6, index=truth.index, dtype=object)

    groups = score_training_by(_training_predictions(truth), truth=truth, by=labels)

    assert list(groups) == ["on", 1]


def test_score_training_by_needs_a_label_for_every_truth_row() -> None:
    """Labels that do not line up with the truth must fail, not score the wrong minutes."""
    truth = _training_truth()
    predictions = _training_predictions(truth)

    with pytest.raises(ValueError, match="by has 3 labels for 10 truth rows"):
        score_training_by(predictions, truth=truth, by=[True, False, True])
    with pytest.raises(ValueError, match="by is missing 1 truth timestamps"):
        score_training_by(predictions, truth=truth, by=pd.Series(data=True, index=truth.index[1:]))
    with pytest.raises(ValueError, match="no scored minutes"):
        score_training_by(predictions, truth=truth, by=pd.Series(np.nan, index=truth.index))


def test_score_needs_truth_for_every_submission_minute() -> None:
    """A truth file that doesn't cover the submission is an organiser error, not an unscored minute."""
    with pytest.raises(ValueError, match="truth is missing"):
        score_submission(validate_submission(_perfect_submission()), truth=_truth().iloc[1:])


def test_score_needs_truth_and_submission_pairs_to_agree() -> None:
    """A truth built for different periods is an organiser error."""
    truth = _truth()
    truth.loc[truth.index[0], PAIR_COL] = "T03->T07"
    with pytest.raises(ValueError, match="pairs differ"):
        score_submission(validate_submission(_perfect_submission()), truth=truth)


def _training_truth() -> pd.DataFrame:
    """Ten scored T03 -> T07 minutes on a training day: power 700 of 1000, L-R of +20 % (L 11, R 9)."""
    index = pd.date_range("2026-02-20 00:00", periods=10, freq="1min", tz="UTC", name=TIMESTAMP_COL)
    pair = PAIRS_BY_NAME[LIDAR_PAIR]
    return pd.DataFrame(
        {
            PAIR_COL: pair.name,
            UPSTREAM_WD_COL: sum(pair.wd_range_deg) / 2,
            UPSTREAM_WS_COL: 9.0,
            UPSTREAM_POWER_COL: 1000.0,
            UPSTREAM_NORMAL_COL: True,
            DOWNSTREAM_NORMAL_COL: True,
            DOWNSTREAM_POWER_COL: 700.0,
            LEFT_LOS_COL: 11.0,
            RIGHT_LOS_COL: 9.0,
        },
        index=index,
    )


def _training_predictions(truth: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({DOWNSTREAM_POWER_COL: 800.0, LEFT_LOS_COL: 10.0, RIGHT_LOS_COL: 10.0}, index=truth.index)


def test_score_training_returns_the_terms_present_without_an_overall_score() -> None:
    """One pair on a training period gives its power term and the L-R term, computed as in the real score."""
    truth = _training_truth()
    truth.loc[truth.index[0], UPSTREAM_NORMAL_COL] = False

    terms = score_training(_training_predictions(truth), truth=truth)

    assert terms == {
        "power_rmse_T03": pytest.approx(0.1),
        "power_minutes_T03": 9,
        "lr_rmse_pct_points": pytest.approx(20.0),
        "lidar_minutes": 9,
        "lidar_blocks": 1,
    }


def test_score_training_ignores_missing_predictions_only_on_unscored_minutes() -> None:
    """A gap in the predictions is fine where the minute is not scored and an error where it is."""
    truth = _training_truth()
    truth.loc[truth.index[0], UPSTREAM_NORMAL_COL] = False
    predictions = _training_predictions(truth)
    predictions.loc[truth.index[0], DOWNSTREAM_POWER_COL] = np.nan

    assert score_training(predictions, truth=truth)["power_minutes_T03"] == 9

    predictions.loc[truth.index[1], LEFT_LOS_COL] = np.nan
    with pytest.raises(ValueError, match="missing or not finite on 1 scored minutes"):
        score_training(predictions, truth=truth)


@pytest.mark.parametrize("col", [DOWNSTREAM_POWER_COL, RIGHT_LOS_COL])
def test_score_training_rejects_an_infinite_prediction_on_a_scored_minute(col: str) -> None:
    """An infinite value must be an error as in a submission, not an infinite or NaN term."""
    truth = _training_truth()
    predictions = _training_predictions(truth)
    predictions.loc[truth.index[3], col] = np.inf

    with pytest.raises(ValueError, match="missing or not finite on 1 scored minutes"):
        score_training(predictions, truth=truth)


def test_score_training_rejects_a_negative_los_speed_on_a_scored_minute() -> None:
    """LOS speeds are magnitudes, so a negative one is rejected as in a submission."""
    truth = _training_truth()
    predictions = _training_predictions(truth)
    predictions.loc[truth.index[3], LEFT_LOS_COL] = -10.0

    with pytest.raises(ValueError, match="negative LOS speed on 1 scored minutes"):
        score_training(predictions, truth=truth)


def test_score_training_raises_when_nothing_is_scored() -> None:
    """A period with no scored minute must not return an empty result that looks like a perfect one."""
    truth = _training_truth()
    truth[UPSTREAM_POWER_COL] = 100.0

    with pytest.raises(ValueError, match="no scored minutes"):
        score_training(_training_predictions(truth), truth=truth)


def test_write_submission_writes_a_file_the_scorer_reads(tmp_path: Path) -> None:
    """The written CSV must pass the scorer's own reader."""
    submission = submission_template()
    submission[[DOWNSTREAM_POWER_COL, LEFT_LOS_COL, RIGHT_LOS_COL]] = [500.0, 6.0, 7.0]
    path = tmp_path / "out" / "submission.csv"

    write_submission(submission, path)

    assert read_submission(path)[DOWNSTREAM_POWER_COL].eq(500.0).all()


def test_write_and_read_submission_take_a_str_path(tmp_path: Path) -> None:
    """A plain string path works as well as a ``Path``."""
    submission = submission_template()
    submission[[DOWNSTREAM_POWER_COL, LEFT_LOS_COL, RIGHT_LOS_COL]] = [500.0, 6.0, 7.0]
    path = str(tmp_path / "out" / "submission.csv")

    write_submission(submission, path)

    assert read_submission(path)[DOWNSTREAM_POWER_COL].eq(500.0).all()


@pytest.mark.parametrize("drop_los", [True, False])
def test_score_training_scores_power_alone_without_los_predictions(*, drop_los: bool) -> None:
    """A power-only model needs no dummy LOS values: absent or all-empty LOS columns just drop the L-R term."""
    truth = _training_truth()
    predictions = _training_predictions(truth)
    if drop_los:
        predictions = predictions.drop(columns=list(LOS_COLS))
    else:
        predictions[list(LOS_COLS)] = np.nan

    terms = score_training(predictions, truth=truth)

    assert terms == {"power_rmse_T03": pytest.approx(0.1), "power_minutes_T03": 10}


def test_score_training_needs_a_power_column() -> None:
    """Without a power column there is nothing to score, so it must be a clear error."""
    truth = _training_truth()

    with pytest.raises(ValueError, match=f"missing the {DOWNSTREAM_POWER_COL} column"):
        score_training(_training_predictions(truth).drop(columns=[DOWNSTREAM_POWER_COL]), truth=truth)


@pytest.mark.parametrize("tz", [None, BST, NEPAL])
def test_score_training_compares_minutes_and_blocks_in_utc(tz: timezone | None) -> None:
    """A naive (taken as UTC) or non-UTC index on either frame scores exactly as UTC, with UTC clock blocks."""
    index = pd.date_range("2026-02-20 00:05", periods=10, freq="1min", tz="UTC", name=TIMESTAMP_COL)
    truth = _lidar_block_truth().set_axis(index)
    predictions = _training_predictions(truth)
    predictions.loc[index[:5], [LEFT_LOS_COL, RIGHT_LOS_COL]] = [11.0, 9.0]
    expected = score_training(predictions, truth=truth)
    shifted = index.tz_localize(None) if tz is None else index.tz_convert(tz)

    assert score_training(predictions.set_axis(shifted), truth=truth) == expected
    assert score_training(predictions, truth=truth.set_axis(shifted)) == expected
    assert expected["lidar_blocks"] == 2


def test_score_training_rejects_duplicated_timestamps() -> None:
    """Duplicated minutes must give a clear error, not a pandas reindexing error."""
    truth = _training_truth()
    predictions = _training_predictions(truth)

    with pytest.raises(ValueError, match="predictions have duplicated timestamps"):
        score_training(pd.concat([predictions, predictions.iloc[:1]]), truth=truth)


@pytest.mark.parametrize("tz", [None, BST])
def test_write_submission_writes_utc_from_a_naive_or_non_utc_index(tmp_path: Path, tz: timezone | None) -> None:
    """A naive index is taken as UTC and a non-UTC one is converted, so both write the template's timestamps."""
    submission = submission_template()
    submission[[DOWNSTREAM_POWER_COL, LEFT_LOS_COL, RIGHT_LOS_COL]] = [500.0, 6.0, 7.0]
    index = pd.DatetimeIndex(submission.index)
    submission.index = index.tz_localize(None) if tz is None else index.tz_convert(tz)
    path = tmp_path / "submission.csv"

    write_submission(submission, path)

    assert read_submission(path).index.equals(submission_template().index)


def test_write_submission_rejects_an_incomplete_submission(tmp_path: Path) -> None:
    """A submission without LOS speeds in the LiDAR pair's minutes must not be written."""
    submission = submission_template()
    submission[DOWNSTREAM_POWER_COL] = 500.0
    path = tmp_path / "submission.csv"

    with pytest.raises(ValueError, match="missing or non-finite"):
        write_submission(submission, path)

    assert not path.exists()


@pytest.mark.parametrize("as_series", [True, False])
def test_score_training_by_rejects_duplicated_truth_timestamps_across_groups(*, as_series: bool) -> None:
    """A minute in the truth twice must fail as in ``score_training``, not be scored once in each group."""
    truth = _training_truth()
    truth = pd.concat([truth, truth.iloc[[0]]])
    labels = [True] * 10 + [False]

    with pytest.raises(ValueError, match="truth have duplicated timestamps"):
        score_training_by(
            _training_predictions(truth.iloc[:10]),
            truth=truth,
            by=pd.Series(labels, index=truth.index) if as_series else labels,
        )


def _truth_10min() -> pd.DataFrame:
    index = pd.date_range("2026-02-20 01:00", periods=4, freq="10min", tz="UTC", name=TIMESTAMP_COL)
    return pd.DataFrame(
        {
            PAIR_COL: "T07->T08",
            UPSTREAM_POWER_COL: [1000.0, 120.0, 1000.0, 1000.0],
            UPSTREAM_SCORED_MINUTES_COL: [10, 8, 7, 10],
            DOWNSTREAM_POWER_COL: [600.0, 500.0, 500.0, 0.0],
        },
        index=index,
    )


def test_score_training_10min_scores_blocks_with_enough_upstream_scored_minutes_and_downstream_power() -> None:
    """Only the first two blocks count: the third has 7 scored minutes and in the fourth T08 makes nothing.

    The second counts although its mean upstream power is under the minute threshold: 8 of its minutes passed it.
    """
    truth = _truth_10min()
    predictions = pd.DataFrame({DOWNSTREAM_POWER_COL: [900.0, 2500.0, np.nan, np.nan]}, index=truth.index)

    terms = score_training_10min(predictions, truth_10min=truth)

    assert terms["power_blocks_10min_T07"] == 2
    assert terms["power_rmse_10min_T07"] == pytest.approx(np.sqrt((0.3**2 + MAX_ABS_POWER_ERROR**2) / 2))
    assert (
        score_training_10min(predictions.fillna(500.0), truth_10min=truth, min_scored_minutes=7)[
            "power_blocks_10min_T07"
        ]
        == 3
    )


def test_score_training_10min_refuses_a_missing_prediction_on_a_scored_block() -> None:
    """A model that leaves a scored block empty must hear about it, not get a better score."""
    truth = _truth_10min()
    predictions = pd.DataFrame({DOWNSTREAM_POWER_COL: [900.0, np.nan, 1.0, 1.0]}, index=truth.index)

    with pytest.raises(ValueError, match="1 scored blocks"):
        score_training_10min(predictions, truth_10min=truth)
    with pytest.raises(ValueError, match="truth_10min have duplicated timestamps"):
        score_training_10min(predictions, truth_10min=pd.concat([truth, truth.iloc[:1]]))
    with pytest.raises(ValueError, match="no scored blocks"):
        score_training_10min(predictions, truth_10min=truth.assign(**{UPSTREAM_SCORED_MINUTES_COL: 0}))
