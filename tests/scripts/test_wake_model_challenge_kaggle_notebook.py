"""The Kaggle notebooks write what the repository's examples write."""

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from hot_open.wake_model_challenge.scoring import (
    PAIRS_BY_NAME,
    TEMPLATE_PATH,
    TRUTH_COLS,
    read_submission,
    score_training,
    submission_pairs,
    write_submission,
)
from scripts.wake_model_challenge_2026.copy_upstream_submission import copy_upstream_submission

pytest.importorskip("kagglehub")
pytest.importorskip("floris")

NOTEBOOK_DIR = Path(__file__).parents[2] / "scripts" / "wake_model_challenge_2026"


def _notebook_definitions(name: str) -> dict[str, Any]:
    """Return a notebook's imports, functions and upper-case constants, without running its cells.

    The notebooks run top to bottom, downloading data as they go, so importing one would run it.
    """
    tree = ast.parse((NOTEBOOK_DIR / name).read_text(encoding="utf-8"))
    kept: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        or (
            isinstance(node, ast.Assign)
            and all(isinstance(target, ast.Name) and target.id.isupper() for target in node.targets)
        )
    ]
    namespace: dict[str, Any] = {}
    exec(compile(ast.Module(body=kept, type_ignores=[]), name, "exec"), namespace)  # noqa: S102 - our own notebook
    return namespace


COPY_NOTEBOOK = _notebook_definitions("kaggle_copy_upstream_notebook.py")
FLORIS_NOTEBOOK = _notebook_definitions("kaggle_floris_notebook.py")
copy_upstream = COPY_NOTEBOOK["copy_upstream"]
fill_sample = FLORIS_NOTEBOOK["fill_sample"]


def _test_table() -> pd.DataFrame:
    """Return a ``test.parquet``-like table: the submission minutes, a lead minute, some missing upstream values."""
    rng = np.random.default_rng(0)
    pairs = submission_pairs()
    n = len(pairs)
    minutes = pd.DataFrame(
        {
            "pair": pairs.to_numpy(),
            "in_period": True,
            "upstream_power_kW": np.where(rng.random(n) > 0.05, rng.uniform(0.0, 2300.0, n), np.nan),
            "upstream_nacelle_wind_speed_ms": np.where(rng.random(n) > 0.05, rng.uniform(3.0, 15.0, n), np.nan),
        },
        index=pairs.index,
    )
    lead = (
        minutes.iloc[[0]]
        .set_axis(pd.DatetimeIndex(minutes.index[:1]) - pd.Timedelta(minutes=1))
        .assign(in_period=False)
    )
    return pd.concat([lead, minutes])


def test_notebook_writes_the_package_copy_upstream_submission(tmp_path: Path) -> None:
    """The notebook avoids the package, so it must not drift from the example the sample submission is built by."""
    test = _test_table()
    expected_path = tmp_path / "expected.csv"
    write_submission(copy_upstream_submission(test[test["in_period"]]), expected_path)
    got_path = tmp_path / "submission.csv"
    copy_upstream(test, pd.read_csv(TEMPLATE_PATH)).to_csv(got_path, index=False)

    pd.testing.assert_frame_equal(pd.read_csv(got_path), pd.read_csv(expected_path))
    read_submission(got_path)


def test_notebook_refuses_rows_out_of_step_with_the_sample() -> None:
    """A test table whose rows are not the sample's would put every prediction on the wrong minute."""
    test = _test_table()
    shifted = pd.read_csv(TEMPLATE_PATH)
    shifted["timestamp_utc"] = np.roll(shifted["timestamp_utc"].to_numpy(), 1)
    with pytest.raises(ValueError, match="not sample_submission"):
        copy_upstream(test, shifted)


def test_floris_notebook_puts_the_example_predictions_in_the_sample(tmp_path: Path) -> None:
    """The FLORIS notebook keeps the sample's row ids and writes the example's values, LOS gaps as 0."""
    predictions = copy_upstream_submission(_test_table().query("in_period"))
    predictions.loc[predictions["pair"].ne("T03->T07"), ["zxtm_126m_left_los_ms", "zxtm_126m_right_los_ms"]] = np.nan
    sample = pd.read_csv(TEMPLATE_PATH)
    path = tmp_path / "submission.csv"
    fill_sample(sample, predictions).to_csv(path, index=False)

    got = read_submission(path)
    expected = predictions.drop(columns="row_id")
    pd.testing.assert_series_equal(got["downstream_power_kW"], expected["downstream_power_kW"], check_names=False)
    lidar = expected["pair"].eq("T03->T07")
    pd.testing.assert_frame_equal(got[lidar], expected[lidar], check_names=False, check_index_type=False)
    assert pd.read_csv(path)["row_id"].tolist() == sample["row_id"].tolist()


@pytest.mark.parametrize(
    ("pair_name", "col"), [("T11->T14", "downstream_power_kW"), ("T03->T07", "zxtm_126m_left_los_ms")]
)
def test_floris_notebook_refuses_a_missing_scored_value(pair_name: str, col: str) -> None:
    """A NaN in a scored cell must not be written as 0: it would be scored as a prediction of zero."""
    predictions = copy_upstream_submission(_test_table().query("in_period"))
    predictions.loc[predictions.index[predictions["pair"].eq(pair_name)][0], col] = np.nan
    with pytest.raises(ValueError, match=f"predictions of {col} are missing"):
        fill_sample(pd.read_csv(TEMPLATE_PATH), predictions)


def test_floris_notebook_refuses_predictions_on_other_minutes() -> None:
    """Predictions in another order would put each value on the wrong row id."""
    predictions = copy_upstream_submission(_test_table().query("in_period")).iloc[::-1]
    with pytest.raises(ValueError, match="not sample_submission"):
        fill_sample(pd.read_csv(TEMPLATE_PATH), predictions)


def _training_table(pair_name: str, *, n: int = 3000) -> pd.DataFrame:
    """Return a training-table-like frame with values on both sides of every scored-minute threshold."""
    rng = np.random.default_rng(1)
    lo, hi = PAIRS_BY_NAME[pair_name].wd_range_deg
    index = pd.date_range("2026-02-01", periods=n, freq="1min", tz="UTC", name="timestamp_utc")
    table = pd.DataFrame(
        {
            "pair": pair_name,
            "upstream_consensus_wind_direction_deg": rng.uniform(lo - 2, hi + 2, n),
            "upstream_nacelle_wind_speed_ms": rng.uniform(5.0, 13.0, n),
            "upstream_power_kW": rng.uniform(50.0, 2300.0, n),
            "downstream_power_kW": np.where(rng.random(n) > 0.02, rng.uniform(-50.0, 2300.0, n), np.nan),
            "upstream_normal": rng.random(n) > 0.1,
            "downstream_normal": pd.Series(rng.random(n) > 0.1, dtype="boolean").mask(rng.random(n) < 0.05).to_numpy(),
            "zxtm_126m_left_los_ms": np.where(rng.random(n) > 0.1, rng.uniform(3.0, 12.0, n), np.nan),
            "zxtm_126m_right_los_ms": np.where(rng.random(n) > 0.1, rng.uniform(3.0, 12.0, n), np.nan),
        },
        index=index,
    )
    table.loc[table.index[:5], "upstream_power_kW"] = 1.0  # below the upstream power threshold: never scored
    return table


@pytest.mark.parametrize("pair_name", ["T03->T07", "T11->T14"])
def test_copy_notebook_training_score_matches_the_package_scorer(pair_name: str) -> None:
    """The copy notebook scores training data without the package, so it must give the package's terms."""
    table = _training_table(pair_name)
    rng = np.random.default_rng(2)
    predictions = pd.DataFrame(
        {
            "downstream_power_kW": rng.uniform(0.0, 2300.0, len(table)),
            "zxtm_126m_left_los_ms": rng.uniform(3.0, 12.0, len(table)),
            "zxtm_126m_right_los_ms": rng.uniform(3.0, 12.0, len(table)),
        },
        index=table.index,
    )
    truth = table.rename(
        columns={
            "upstream_consensus_wind_direction_deg": "upstream_consensus_wind_direction_deg",
            "upstream_nacelle_wind_speed_ms": "upstream_nacelle_wind_speed_ms",
        }
    )[list(TRUTH_COLS)]
    if pair_name != "T03->T07":
        table = table.drop(columns=["zxtm_126m_left_los_ms", "zxtm_126m_right_los_ms"])
        truth[["zxtm_126m_left_los_ms", "zxtm_126m_right_los_ms"]] = np.nan
    expected = score_training(predictions, truth=truth)
    got = COPY_NOTEBOOK["training_score"](table, predictions)

    upstream = PAIRS_BY_NAME[pair_name].upstream
    assert got["power_minutes"] == expected[f"power_minutes_{upstream}"]
    assert got["power_rmse"] == pytest.approx(expected[f"power_rmse_{upstream}"])
    if pair_name == "T03->T07":
        assert expected["lidar_blocks"] > 0
        assert got["lidar_blocks"] == expected["lidar_blocks"]
        assert got["lr_rmse_pct_points"] == pytest.approx(expected["lr_rmse_pct_points"])
