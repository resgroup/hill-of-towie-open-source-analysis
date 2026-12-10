# %% [markdown]
# # Hill of Towie wake model challenge: FLORIS worked example
#
# Runs the repository's FLORIS worked example
# ([`example_submission.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/example_submission.py))
# on the scoring-day inputs, which are the competition's `scoring_day_inputs` folder. For every scoring period it
# uses only the upstream turbine's 1 Hz data: FLORIS gets the upstream turbine's wind speed (scaled by a fitted `k`),
# wind direction and turbulence intensity, and its measured yaw misalignment, and predicts the downstream turbine's
# power and, for T03 -> T07, the ZXTM LOS speeds. See the
# [participant instructions](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/README.md#worked-example-floris)
# for the method.
#
# The example is not in the `hot-open` package, so the notebook clones the repository and installs it with FLORIS:
# turn on internet access in the notebook's settings. It takes a few minutes.

# %%
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import kagglehub
import pandas as pd

COMPETITION = "hill-of-towie-wind-turbine-wake-model-challenge"
REPO_URL = "https://github.com/resgroup/hill-of-towie-open-source-analysis"
REPO_REF = "main"
VALUE_COLS = ["downstream_power_kW", "zxtm_126m_left_los_ms", "zxtm_126m_right_los_ms"]
# outside the working folder, so the notebook's output is only submission.csv
WORK_DIR = Path(tempfile.gettempdir()) / "hill-of-towie"


def install_repository(ref: str = REPO_REF) -> None:
    """Clone the repository at ``ref``, install it and FLORIS, and make its ``scripts`` importable."""
    clone = WORK_DIR / "hill-of-towie-open-source-analysis"
    if not clone.exists():
        git_clone = ["git", "clone", "--depth", "1", "--branch", ref, REPO_URL, str(clone)]
        subprocess.run(git_clone, check=True)  # noqa: S603 - fixed arguments; git from PATH, as on Kaggle
    pip_install = [sys.executable, "-m", "pip", "install", "-q", str(clone), "floris>=4.7"]
    subprocess.run(pip_install, check=True)  # noqa: S603 - fixed arguments
    sys.path.insert(0, str(clone))


def fill_sample(sample: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Return ``sample`` with its value columns from ``predictions``, indexed by UTC minute in the sample's order."""
    times = pd.DatetimeIndex(pd.to_datetime(sample["timestamp_utc"], utc=True, format="ISO8601"))
    if not times.equals(pd.DatetimeIndex(predictions.index)):
        msg = "the predictions' minutes are not sample_submission.csv's rows"
        raise ValueError(msg)
    submission = sample.copy()
    for col in VALUE_COLS:
        # LOS predictions exist only in T03 -> T07 rows; the other rows need a number but are not scored
        submission[col] = predictions[col].fillna(0.0).to_numpy()
    return submission


# %%
if __name__ == "__main__":  # true in a notebook too; keeps an import from installing or downloading
    # a fresh cache: the fastlog cache is keyed without its folder, so it must not hold another copy of these days
    os.environ["HOT_OPEN_CACHE_DIR"] = str(WORK_DIR / "cache")
    try:
        from scripts.wake_model_challenge_2026.example_submission import make_example_submission
    except ImportError:  # not run from a clone of the repository, as on Kaggle
        install_repository()
        from scripts.wake_model_challenge_2026.example_submission import make_example_submission
    from hot_open.unpack import unpack_local_meta_data

    data_dir = Path(kagglehub.competition_download(COMPETITION))
    predictions = make_example_submission(
        fastlog_dirs=[data_dir / "scoring_day_inputs" / "turbine_fastlog" / "Filestore"],
        metadata_df=unpack_local_meta_data(),
    )
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    submission = fill_sample(sample, predictions)
    submission.to_csv("submission.csv", index=False, lineterminator="\n")
    print(f"wrote submission.csv: {len(submission)} rows")
