# %% [markdown]
# # Wakes in the Wild: getting started
#
# In this notebook we'll take a first look at the data, then make the simplest valid submission: the downstream
# turbine makes the same power as the upstream turbine, and both ZXTM LOS speeds equal the upstream turbine's nacelle
# wind speed. There is no wake in it, so it is a baseline to beat rather than a model. Its submission is on the
# [leaderboard](https://www.kaggle.com/competitions/wakes-in-the-wild/leaderboard) as the benchmark
# `copy_upstream_baseline.csv`.
#
# Notebook contents:
# 1. Load the files
# 2. Look at a sample of T03 → T07 data
# 3. Look at the wake in the training data
# 4. Look at wake steering in the training data
# 5. Score the copy method on the training data
# 6. Look at the scoring periods
# 7. Write the submission
#
# We only need pandas (with pyarrow, to read parquet), numpy, matplotlib and kagglehub. In a Kaggle notebook with the
# competition's data attached, kagglehub reads the attached files; elsewhere it downloads them (accept the competition
# rules first).

# %%
from pathlib import Path

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COMPETITION = "wakes-in-the-wild"
LOS_COLS = ["zxtm_126m_left_los_ms", "zxtm_126m_right_los_ms"]
# bearing of the upstream turbine from the downstream one, and the scored wind direction window (bearing +/- 15)
PAIRS = {
    "T03->T07": {"bearing": 209.0, "window": (194.0, 224.0)},
    "T11->T14": {"bearing": 238.0, "window": (223.0, 253.0)},
    "T07->T08": {"bearing": 276.0, "window": (261.0, 291.0)},
    "T07->T04": {"bearing": 327.0, "window": (312.0, 342.0)},
}
TRAIN_PAIRS = ["T03->T07", "T11->T14", "T07->T04"]  # T08 has no 1 Hz power in the training data
UPSTREAM_POWER_RANGE_KW = (250.0, 2250.0)
MAX_ABS_POWER_ERROR = 1.0
MIN_LIDAR_MINUTES_PER_BLOCK = 5

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def competition_file(name: str) -> Path:
    """Return the path of one of the competition's files, downloading it if it is not attached."""
    return Path(kagglehub.competition_download(COMPETITION, path=name))


def train_file(pair: str) -> str:
    return f"train_{pair.replace('->', '_')}.parquet"


def operating_minutes(minutes: pd.DataFrame) -> pd.Series:
    """Minutes passing the scored-minute filter except the wind direction window."""
    return (
        minutes["upstream_power_kW"].ge(UPSTREAM_POWER_RANGE_KW[0])
        & minutes["upstream_power_kW"].lt(UPSTREAM_POWER_RANGE_KW[1])
        & minutes["upstream_normal"].astype("boolean").fillna(value=False)
        & minutes["downstream_normal"].astype("boolean").fillna(value=False)
    ).astype(bool)


def binned_median(x: pd.Series, y: pd.Series, *, bin_width: float = 2.0, min_count: int = 20) -> pd.Series:
    """Median of ``y`` in bins of ``x``, by bin centre; bins with under ``min_count`` values are dropped."""
    centres = (x / bin_width).round() * bin_width
    grouped = y.groupby(centres)
    return grouped.median()[grouped.count() >= min_count]


def left_minus_right_pct(left: pd.Series, right: pd.Series) -> pd.Series:
    mean = (left.abs() + right.abs()) / 2
    return 100 * (left.abs() - right.abs()) / mean.where(mean > 0)


# hot-open's `score_training` does the same; it is written out here so that this notebook needs no internet access.
def training_score(train: pd.DataFrame, predictions: pd.DataFrame) -> dict[str, float | int]:
    """Score ``predictions`` on a training table as the challenge scores them: power RMSE and, with LOS, L-R RMSE.

    ``predictions`` has ``downstream_power_kW`` and, for T03 -> T07, the LOS columns, on ``train``'s index.
    """
    pair = train["pair"].iloc[0]
    lo, hi = PAIRS[pair]["window"]
    scored = (
        train["upstream_consensus_wind_direction_deg"].ge(lo)
        & train["upstream_consensus_wind_direction_deg"].lt(hi)
        & operating_minutes(train)
        & train["downstream_power_kW"].notna()
    )
    error = (predictions["downstream_power_kW"] - train["downstream_power_kW"]) / train["upstream_power_kW"]
    error = error[scored].clip(-MAX_ABS_POWER_ERROR, MAX_ABS_POWER_ERROR)
    terms: dict[str, float | int] = {
        "power_rmse": float(np.sqrt((error**2).mean())),
        "power_minutes": int(scored.sum()),
    }
    if all(col in train.columns for col in LOS_COLS):
        lidar = scored & train[LOS_COLS].notna().all(axis=1)
        blocks = train.index[lidar].floor("10min")
        counts = pd.Series(1, index=blocks).groupby(level=0).sum()
        keep = counts.index[counts >= MIN_LIDAR_MINUTES_PER_BLOCK]
        measured = train.loc[lidar, LOS_COLS].groupby(blocks).mean().loc[keep]
        predicted = predictions.loc[lidar, LOS_COLS].groupby(blocks).mean().loc[keep]
        lr_error = left_minus_right_pct(*(predicted[c] for c in LOS_COLS)).fillna(0.0) - left_minus_right_pct(
            *(measured[c] for c in LOS_COLS)
        ).fillna(0.0)
        terms["lr_rmse_pct_points"] = float(np.sqrt((lr_error**2).mean()))
        terms["lidar_blocks"] = len(keep)
    return terms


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
        submission[col] = minutes["upstream_nacelle_wind_speed_ms"].fillna(0.0).to_numpy()
    return submission


# %% [markdown]
# ## 1. Load the files
#
# There is one training table per pair, with one row per minute from January to April 2026, and one table for the
# scoring periods, `test.parquet`. The Data page describes every file and column.
#
# The inflow columns all come from the upstream turbine. `upstream_nacelle_wind_speed_ms` is its nacelle anemometer
# (Siemens tag `AcWindSp_AcWindSp`), measured behind the rotor. `upstream_consensus_wind_direction_deg` is the
# Dynamic Yaw (DY) controller's consensus wind direction, in true north
# (`computed_core_post_processed_consensus_wind_direction_true_degrees`). `upstream_nacelle_ti` is the turbulence
# intensity of the 1 Hz nacelle wind speed over the 10 minutes centred on the minute.

# %%
data_dir = Path(kagglehub.competition_download(COMPETITION))
for path in sorted(data_dir.iterdir()):
    size = f"{path.stat().st_size / 1e6:6.1f} MB" if path.is_file() else "folder"
    print(f"{path.name:32} {size}")

# %%
train = {pair: pd.read_parquet(competition_file(train_file(pair))) for pair in TRAIN_PAIRS}
for pair, table in train.items():
    print(f"{pair}: {len(table):,} minutes, {table.index.min()} to {table.index.max()}")
train["T03->T07"].head()

# %%
train["T03->T07"].describe().T.round(2)

# %% [markdown]
# ## 2. Sample of T03 → T07 data
#
# Let's start with a sample from 2026-02-20 to see what the data looks like. The wind blows from T03 towards T07
# (about 209°) for much of this night, and wake steering is toggled on (shaded, controlled) and off (baseline). In
# the controlled minutes T03 applies a yaw offset and T07 sees less of its wake. The ZXTM on T07 shows where the wake
# is: the beam on the wake's side sees the lower speed.

# %%
night = train["T03->T07"].loc["2026-02-20 00:00":"2026-02-20 04:19"]
fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
axes[0].plot(night.index, night["upstream_power_kW"], label="T03 (upstream)")
axes[0].plot(night.index, night["downstream_power_kW"], label="T07 (downstream)")
axes[0].set_ylabel("power [kW]")
axes[1].plot(night.index, night["upstream_consensus_wind_direction_deg"], color="tab:gray")
axes[1].axhline(PAIRS["T03->T07"]["bearing"], color="black", linestyle="--", label="T03 bearing from T07")
axes[1].axhspan(*PAIRS["T03->T07"]["window"], color="tab:orange", alpha=0.15, label="scored window")
axes[1].set_ylabel("wind direction [°]")
axes[2].plot(night.index, night["upstream_yaw_misalignment_deg"], color="tab:purple")
axes[2].set_ylabel("T03 yaw\nmisalignment [°]")
axes[3].plot(night.index, night["zxtm_126m_left_los_ms"], ".", label="Left beam")
axes[3].plot(night.index, night["zxtm_126m_right_los_ms"], ".", label="Right beam")
axes[3].set_ylabel("ZXTM LOS [m/s]")
for ax in axes:
    ax.fill_between(
        night.index,
        0,
        1,
        where=night["upstream_toggle_on"],
        step="post",
        transform=ax.get_xaxis_transform(),
        color="tab:green",
        alpha=0.12,
    )
    ax.legend(loc="upper right") if ax.get_legend_handles_labels()[0] else None
axes[0].set_title("T03 → T07 on 2026-02-20 (green: controlled, wake steering toggle on)")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 3. The wake in the training data
#
# Next we plot downstream power over upstream power, binned by wind direction. As the scoring does, we keep the
# minutes where both turbines operate normally and the upstream power is between 250 and 2,250 kW.
#
# The dip is the wake, and its deepest point should be near the bearing between the turbines (dashed line). The shaded
# band is the pair's scored wind direction window, which is the bearing ± 15°.
#
# We leave T07 → T04 out here: T07 applies no yaw offsets in the training data, so its baseline and controlled
# minutes differ only in their wind conditions.

# %%
STEERING_PAIRS = ["T03->T07", "T11->T14"]
fig, axes = plt.subplots(1, len(STEERING_PAIRS), figsize=(12, 4), sharey=True)
for ax, pair in zip(axes, STEERING_PAIRS, strict=True):
    table = train[pair]
    bearing, window = PAIRS[pair]["bearing"], PAIRS[pair]["window"]
    near = operating_minutes(table) & table["upstream_consensus_wind_direction_deg"].between(bearing - 40, bearing + 40)
    ratio = table["downstream_power_kW"] / table["upstream_power_kW"]
    for label, mask in (("baseline", table["upstream_toggle_off"]), ("controlled", table["upstream_toggle_on"])):
        curve = binned_median(table.loc[near & mask, "upstream_consensus_wind_direction_deg"], ratio[near & mask])
        ax.plot(curve.index, curve.to_numpy(), marker=".", label=label)
    ax.axvline(bearing, color="black", linestyle="--")
    ax.axvspan(*window, color="tab:orange", alpha=0.15)
    ax.set_title(pair)
    ax.set_xlabel("wind direction [°]")
axes[0].set_ylabel("downstream / upstream power [-]")
axes[0].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# The number of scored minutes in the training data, per pair:


# %%
def mean_abs_misalignment(table, toggle_col):
    rows = table["upstream_scored"] & table[toggle_col]
    return table.loc[rows, "upstream_yaw_misalignment_deg"].abs().mean()


summary = pd.DataFrame(
    {
        pair: {
            "minutes": len(table),
            "upstream_scored": int(table["upstream_scored"].sum()),
            "toggle on (of those)": int((table["upstream_scored"] & table["upstream_toggle_on"]).sum()),
            # >1 deg: toggling changes a steering turbine's mean |misalignment| by several degrees, far more
            # than ordinary yaw-tracking noise (a few tenths of a degree either way).
            "upwind can steer": int(
                mean_abs_misalignment(table, "upstream_toggle_on") - mean_abs_misalignment(table, "upstream_toggle_off")
                > 1.0
            ),
            "mean power ratio": float(
                (table["downstream_power_kW"] / table["upstream_power_kW"])[
                    table["upstream_scored"] & table["downstream_normal"].astype("boolean").fillna(value=False)
                ].mean()
            ),
        }
        for pair, table in train.items()
    }
).T.astype({"minutes": int, "upstream_scored": int, "toggle on (of those)": int, "upwind can steer": int})
summary.round(3)

# %% [markdown]
# ## 4. Wake steering in the training data
#
# The first two plots show the upstream turbine's yaw misalignment by wind direction. In baseline minutes (toggle off)
# it stays near zero. In controlled minutes (toggle on) T03 and T11 apply yaw offsets to deflect the wake away from
# the downstream turbine. T07 applies no yaw offsets in the training data.
#
# The third plot shows the ZXTM's left minus right (L-R) LOS difference on T07, which tells us which side of T07's
# rotor T03's wake is on.

# %%
t03 = train["T03->T07"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, pair in zip(axes[:2], ["T03->T07", "T11->T14"], strict=True):
    table = train[pair]
    bearing = PAIRS[pair]["bearing"]
    near = operating_minutes(table) & table["upstream_consensus_wind_direction_deg"].between(bearing - 40, bearing + 40)
    for label, mask in (("baseline", table["upstream_toggle_off"]), ("controlled", table["upstream_toggle_on"])):
        curve = binned_median(
            table.loc[near & mask, "upstream_consensus_wind_direction_deg"],
            table.loc[near & mask, "upstream_yaw_misalignment_deg"],
        )
        ax.plot(curve.index, curve.to_numpy(), marker=".", label=label)
    ax.axvline(bearing, color="black", linestyle="--")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"{pair.split('->')[0]} yaw misalignment")
    ax.set_xlabel("wind direction [°]")
    ax.set_ylabel("yaw misalignment [°]")
axes[0].legend()
near = (
    operating_minutes(t03)
    & t03["upstream_consensus_wind_direction_deg"].between(169, 249)
    & t03[LOS_COLS].notna().all(axis=1)
)
lr = left_minus_right_pct(t03["zxtm_126m_left_los_ms"], t03["zxtm_126m_right_los_ms"])
for label, mask in (("baseline", t03["upstream_toggle_off"]), ("controlled", t03["upstream_toggle_on"])):
    curve = binned_median(t03.loc[near & mask, "upstream_consensus_wind_direction_deg"], lr[near & mask])
    axes[2].plot(curve.index, curve.to_numpy(), marker=".", label=label)
axes[2].axvline(PAIRS["T03->T07"]["bearing"], color="black", linestyle="--")
axes[2].axhline(0, color="black", linewidth=0.8)
axes[2].set_title("ZXTM on T07: L−R at 126 m")
axes[2].set_xlabel("wind direction [°]")
axes[2].set_ylabel("L−R [%]")
axes[2].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# You might expect wake steering to make L-R bigger, but in the controlled minutes it is smaller. L-R is biggest when
# the wake covers one beam and not the other: in the baseline minutes it is strongly positive a few degrees below the
# bearing, strongly negative a few degrees above it, and changes sign close to the bearing. T03's yaw offsets push
# the wake further the way it already leans, partly off the ZXTM's scan circle, whose radius at 126 m (about 34 m) is
# smaller than T07's rotor radius (41 m). The beam on the wake's side then sees more wind, and the other beam changes
# less, so the difference shrinks.
#
# The plots below show this for each beam: its LOS speed divided by T03's nacelle wind speed. In the controlled
# minutes the dip on the wake's side is shallower. T03's nacelle wind speed is about the same in both, so the change is
# not a change in wind speed.

# %%
near = operating_minutes(t03) & t03["upstream_consensus_wind_direction_deg"].between(169, 249)
near &= t03[LOS_COLS].notna().all(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (side, col) in zip(axes, (("Left", LOS_COLS[0]), ("Right", LOS_COLS[1])), strict=True):
    speed_ratio = t03[col].abs() / t03["upstream_nacelle_wind_speed_ms"]
    for label, mask in (("baseline", t03["upstream_toggle_off"]), ("controlled", t03["upstream_toggle_on"])):
        rows = near & mask
        curve = binned_median(t03.loc[rows, "upstream_consensus_wind_direction_deg"], speed_ratio[rows])
        ax.plot(curve.index, curve.to_numpy(), marker=".", label=label)
    ax.axvline(PAIRS["T03->T07"]["bearing"], color="black", linestyle="--")
    ax.set_title(f"ZXTM on T07: {side} beam at 126 m")
    ax.set_xlabel("wind direction [°]")
axes[0].set_ylabel("|LOS| / T03 nacelle wind speed [-]")
axes[0].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Score the copy on the training data
#
# The copy predicts that the downstream turbine makes the upstream turbine's power, so its error is the wake loss. We
# pick the scored minutes and calculate the errors as the Evaluation page describes; the competition score combines
# these terms. A wake model should beat these numbers.

# %%
copy_scores = {}
for pair, table in train.items():
    predictions = pd.DataFrame({"downstream_power_kW": table["upstream_power_kW"]})
    if pair == "T03->T07":
        for col in LOS_COLS:
            predictions[col] = table["upstream_nacelle_wind_speed_ms"]
    copy_scores[pair] = training_score(table, predictions)
pd.DataFrame(copy_scores).T

# %%
lo, hi = PAIRS["T03->T07"]["window"]
scored = (
    t03["upstream_consensus_wind_direction_deg"].ge(lo)
    & t03["upstream_consensus_wind_direction_deg"].lt(hi)
    & operating_minutes(t03)
)
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(t03.loc[scored, "upstream_power_kW"], t03.loc[scored, "downstream_power_kW"], s=3, alpha=0.3)
ax.plot([0, 2300], [0, 2300], color="black", linewidth=0.8, label="the copy")
ax.set_xlabel("T03 power [kW]")
ax.set_ylabel("T07 power [kW]")
ax.set_title("T03 → T07 scored minutes, training data")
ax.legend()
ax.set_aspect("equal")
plt.show()

# %% [markdown]
# ## 6. The scoring periods
#
# `test.parquet` has the upstream turbine's minute values for each scoring period and the hour either side. The rows
# where `in_period` is true are the rows of the submission. The plots show the upstream wind direction in each period
# against the pair's scored window.

# %%
test = pd.read_parquet(competition_file("test.parquet"))
periods = (
    test[test["in_period"]]
    .reset_index()
    .groupby("period_start")
    .agg(pair=("pair", "first"), last_minute=("timestamp_utc", "max"), minutes=("timestamp_utc", "size"))
)
print(f"{len(test):,} rows, {int(test['in_period'].sum()):,} to predict")
periods

# %%
fig, axes = plt.subplots(2, 5, figsize=(16, 6))
for ax, (period_start, rows) in zip(axes.flat, test.groupby("period_start"), strict=True):
    pair = rows["pair"].iloc[0]
    ax.plot(rows.index, rows["upstream_consensus_wind_direction_deg"], color="tab:gray", linewidth=0.8)
    ax.axhspan(*PAIRS[pair]["window"], color="tab:orange", alpha=0.15)
    ax.axvspan(rows.index[rows["in_period"]][0], rows.index[rows["in_period"]][-1], color="tab:green", alpha=0.08)
    ax.set_title(f"{pair}\n{period_start:%Y-%m-%d %H:%M}", fontsize=9)
    ax.tick_params(axis="x", labelbottom=False)
for ax in axes[:, 0]:
    ax.set_ylabel("wind direction [°]")
fig.suptitle("Upstream wind direction in each scoring period (green) and its hour either side; orange: scored window")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Write the submission
#
# We fill the rows of the sample submission from `test.parquet` and write `submission.csv`, which is the file to
# submit. It is the same file as the benchmark `copy_upstream_baseline.csv` on the
# [leaderboard](https://www.kaggle.com/competitions/wakes-in-the-wild/leaderboard).
#
# To go further, replace the copy with a wake model: the
# [FLORIS worked example notebook](https://www.kaggle.com/code/alexclerc/wakes-in-the-wild-floris) is one way to
# start.

# %%
sample = pd.read_csv(competition_file("sample_submission.csv"))
submission = copy_upstream(test, sample)
submission.to_csv("submission.csv", index=False, lineterminator="\n")
print(f"wrote submission.csv: {len(submission)} rows")
submission.head()
