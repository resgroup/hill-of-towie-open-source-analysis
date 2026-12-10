# %% [markdown]
# # Hill of Towie wake model challenge: copy the upstream turbine
#
# The simplest valid submission: every minute's downstream power is the upstream turbine's power in that minute,
# and both ZXTM LOS speeds are the upstream turbine's nacelle wind speed. There is no wake in it, so it is a format
# check and a floor to beat, not a model.
#
# It needs only pandas and kagglehub. In a Kaggle notebook with the competition's data attached, kagglehub reads the
# attached files; elsewhere it downloads them (accept the competition rules first). The participant instructions
# are in the [repository](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/README.md).

# %%
from pathlib import Path

import kagglehub
import pandas as pd

COMPETITION = "hill-of-towie-wind-turbine-wake-model-challenge"
LOS_COLS = ["zxtm_126m_left_los_ms", "zxtm_126m_right_los_ms"]


def competition_file(name: str) -> Path:
    """Return the path of one of the competition's files, downloading it if it is not attached."""
    return Path(kagglehub.competition_download(COMPETITION, path=name))


def copy_upstream(test: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Return ``sample`` with its value columns filled from the ``in_period`` rows of ``test``.

    The ``in_period`` rows of ``test.parquet`` are the submission's rows, in the same order.
    """
    minutes = test[test["in_period"]]
    times = pd.to_datetime(sample["timestamp_utc"], utc=True, format="ISO8601")
    same_times = (times.to_numpy() == minutes.index.to_numpy()).all()
    if not same_times or not (sample["pair"].to_numpy() == minutes["pair"].to_numpy()).all():
        msg = "test.parquet's in_period rows are not sample_submission.csv's rows"
        raise ValueError(msg)
    submission = sample.copy()
    # a minute with no upstream data is never scored, so any finite value will do there
    submission["downstream_power_kW"] = minutes["upstream_power_kW"].fillna(0.0).to_numpy()
    # the LOS columns are only read in T03 -> T07 rows; filling every row keeps this short
    for col in LOS_COLS:
        submission[col] = minutes["ws_raw"].fillna(0.0).to_numpy()
    return submission


# %%
if __name__ == "__main__":  # true in a notebook too; keeps an import from downloading
    test = pd.read_parquet(competition_file("test.parquet"))
    sample = pd.read_csv(competition_file("sample_submission.csv"))
    submission = copy_upstream(test, sample)
    submission.to_csv("submission.csv", index=False, lineterminator="\n")
    print(f"wrote submission.csv: {len(submission)} rows")
