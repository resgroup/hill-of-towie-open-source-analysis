"""The Kaggle notebooks write what the repository's examples write."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hot_open.wake_model_challenge.scoring import TEMPLATE_PATH, read_submission, submission_pairs, write_submission
from scripts.wake_model_challenge_2026.copy_upstream_submission import copy_upstream_submission
from scripts.wake_model_challenge_2026.kaggle_copy_upstream_notebook import copy_upstream
from scripts.wake_model_challenge_2026.kaggle_floris_notebook import fill_sample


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
            "ws_raw": np.where(rng.random(n) > 0.05, rng.uniform(3.0, 15.0, n), np.nan),
        },
        index=pairs.index,
    )
    lead = minutes.iloc[[0]].set_axis(minutes.index[:1] - pd.Timedelta(minutes=1)).assign(in_period=False)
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


def test_floris_notebook_refuses_predictions_on_other_minutes() -> None:
    """Predictions in another order would put each value on the wrong row id."""
    predictions = copy_upstream_submission(_test_table().query("in_period")).iloc[::-1]
    with pytest.raises(ValueError, match="not sample_submission"):
        fill_sample(pd.read_csv(TEMPLATE_PATH), predictions)
