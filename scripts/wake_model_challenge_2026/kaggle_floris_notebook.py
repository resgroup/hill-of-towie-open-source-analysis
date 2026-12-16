# %% [markdown]
# # Wakes in the Wild: FLORIS worked example
#
# In this notebook we'll make a submission with [FLORIS](https://github.com/NatLabRockies/floris), an open source
# engineering wake model. It is a starting point for your own wake model: the wake parameters are FLORIS defaults and
# nothing is tuned to Hill of Towie yet. Its submission is on the
# [leaderboard](https://www.kaggle.com/competitions/wakes-in-the-wild/leaderboard) as the benchmark
# `floris_worked_example.csv`.
#
# We only use data that every participant has: the public training data and, for the scoring periods, the upstream
# turbine's data.
#
# Notebook contents:
# 1. Install the repository and FLORIS
# 2. Look at the wind farm and the four pairs
# 3. Build the FLORIS model and see how yaw misalignment deflects the wake
# 4. Check the method on T03 → T07 training data
# 5. Predict the scoring periods
# 6. Write the submission
#
# The method is the same as the repository's
# [`example_submission.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/v0.5.5/scripts/wake_model_challenge_2026/example_submission.py),
# and the
# [repository README](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/v0.5.5/scripts/wake_model_challenge_2026/README.md#worked-example-floris)
# has more detail.
#
# Before running, turn on internet access in the notebook's settings: we clone the repository and install it with
# FLORIS. The whole notebook takes about ten minutes.

# %%
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

COMPETITION = "wakes-in-the-wild"
REPO_URL = "https://github.com/resgroup/hill-of-towie-open-source-analysis"
REPO_REF = "v0.5.5"
VALUE_COLS = ["downstream_power_kW", "zxtm_126m_left_los_ms", "zxtm_126m_right_los_ms"]
LIDAR_PAIR = "T03->T07"
TOGGLE_LABELS = {"off": "baseline (toggle off)", "on": "controlled (toggle on)"}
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


# %% [markdown]
# ## 1. Install the repository and FLORIS
#
# We install before importing pandas, numpy and matplotlib, so that the versions pip settles on are the ones we use.

# %%
# a fresh cache: the fastlog cache is keyed without its folder, so it must not hold another copy of these days
os.environ["HOT_OPEN_CACHE_DIR"] = str(WORK_DIR / "cache")
try:
    import scripts.wake_model_challenge_2026.example_submission as example
except ImportError:  # not run from a clone of the repository, as on Kaggle
    install_repository()
    import scripts.wake_model_challenge_2026.example_submission as example

import floris
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from floris.flow_visualization import visualize_cut_plane

from hot_open.parquet_io import read_parquet
from hot_open.unpack import unpack_local_meta_data
from hot_open.wake_model_challenge.layout import aligned_wind_direction_and_distance, turbine_xy
from hot_open.wake_model_challenge.minute_data import FREE_STREAM_COLS, UPSTREAM_YAW_MISALIGNMENT_COL
from hot_open.wake_model_challenge.scoring import (
    PAIRS,
    PAIRS_BY_NAME,
    UPSTREAM_WTGS,
    score_training,
    scored_minutes,
    submission_template,
)
from hot_open.wake_model_challenge.truth import training_truth_from_minutes
from hot_open.wake_model_challenge.zxtm import read_zxtm_minute_means
from scripts.wake_model_challenge_2026.baseline_training_scores import copy_upstream_predictions, floris_predictions
from scripts.wake_model_challenge_2026.hot_floris import load_hot_floris_model, run_floris


def fill_sample(sample: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Return ``sample`` with its value columns from ``predictions``, indexed by UTC minute in the sample's order.

    Raise if a scored value is missing: only the LOS cells outside T03 -> T07, which are not scored, are set to 0.
    """
    times = pd.DatetimeIndex(pd.to_datetime(sample["timestamp_utc"], utc=True, format="ISO8601"))
    if not times.equals(pd.DatetimeIndex(predictions.index)):
        msg = "the predictions' minutes are not sample_submission.csv's rows"
        raise ValueError(msg)
    submission = sample.copy()
    lidar_rows = sample["pair"].eq(LIDAR_PAIR).to_numpy()
    for col in VALUE_COLS:
        values = predictions[col].to_numpy(dtype=float)
        if col != "downstream_power_kW":
            values = np.where(lidar_rows | ~np.isnan(values), values, 0.0)
        if np.isnan(values).any():
            msg = f"{int(np.isnan(values).sum())} predictions of {col} are missing"
            raise ValueError(msg)
        submission[col] = values
    return submission


def binned_median(x: pd.Series, y: pd.Series, *, bin_width: float = 2.0, min_count: int = 20) -> pd.Series:
    """Median of ``y`` in bins of ``x``, by bin centre; bins with under ``min_count`` values are dropped."""
    centres = (x / bin_width).round() * bin_width
    grouped = y.groupby(centres)
    return grouped.median()[grouped.count() >= min_count]


plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)  # the example's steps log what they do

print(f"FLORIS {floris.__version__}")
data_dir = Path(kagglehub.competition_download(COMPETITION))
fastlog_dirs = [data_dir / "scoring_day_inputs" / "turbine_fastlog" / "Filestore"]

# %% [markdown]
# ## 2. The wind farm and the four pairs
#
# Turbine positions come from the open dataset's metadata. `unpack_local_meta_data` downloads it from Zenodo, as it does
# every file of the open dataset; if Zenodo refuses, we use the copy in the competition data,
# `Hill_of_Towie_turbine_metadata.csv`. The table has each pair's bearing, spacing and scored wind direction window. In
# the map each arrow points from an upstream turbine to the downstream turbine in its wake.

# %%
try:
    metadata_df = unpack_local_meta_data()
except OSError as err:  # requests' errors are OSErrors
    print(f"Zenodo download failed ({err}); using the competition data's copy")
    metadata_df = unpack_local_meta_data(data_dir=data_dir)
xy = turbine_xy(metadata_df)
pair_table = pd.DataFrame(
    [
        dict(
            zip(
                ["bearing_deg", "spacing_m"],
                aligned_wind_direction_and_distance(xy, upstream=pair.upstream, downstream=pair.downstream),
                strict=True,
            ),
            pair=pair.name,
            scored_window_deg=pair.wd_range_deg,
            periods=len(pair.periods),
        )
        for pair in PAIRS
    ]
).set_index("pair")
pair_table["spacing_D"] = pair_table["spacing_m"] / 82.0
pair_table.round(1)

# %%
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(xy["x"], xy["y"], color="tab:gray")
for name, row in xy.iterrows():
    ax.annotate(name, (row["x"], row["y"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
for pair in PAIRS:
    (x0, y0), (x1, y1) = xy.loc[pair.upstream], xy.loc[pair.downstream]
    ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "->", "color": "tab:red", "linewidth": 1.5})
ax.set_aspect("equal")
ax.set_xlabel("east [m]")
ax.set_ylabel("north [m]")
ax.set_title("Hill of Towie: the four pairs, upstream → downstream")
plt.show()

# %% [markdown]
# ## 3. The FLORIS model
#
# We model every turbine as a generic 2.3 MW turbine with an 82 m rotor, because no manufacturer power curve is
# published. The wake models are FLORIS's defaults. The plot shows the power and thrust curves the model uses.

# %%
fmodel, turbine_names = load_hot_floris_model(metadata_df)
print("wake models:", fmodel.core.wake.model_strings)
turbine = fmodel.core.farm.turbine_definitions[0]
table = turbine["power_thrust_table"]
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(table["wind_speed"], table["power"], label="power [kW]")
ax.set_xlabel("wind speed [m/s]")
ax.set_ylabel("power [kW]")
ax2 = ax.twinx()
ax2.plot(table["wind_speed"], table["thrust_coefficient"], color="tab:orange", label="Ct [-]")
ax2.set_ylabel("thrust coefficient [-]")
ax.set_xlim(0, 26)
ax.set_title(f"{turbine['turbine_type']}: rotor {turbine['rotor_diameter']} m, hub {turbine['hub_height']} m")
plt.show()

# %% [markdown]
# First let's see what yaw misalignment does to a wake. Below is the hub-height flow behind T03 with T07 directly
# downstream, at 8 m/s and 6% TI, drawn with the wind from the left. T03 is aligned with the wind, then given a yaw
# misalignment of -20° and +20°, which moves the wake to one side or the other.
#
# Take care with the sign: FLORIS yaw angles are positive counter-clockwise seen from above, which is the opposite of
# the challenge's yaw misalignment. The target yaw offset the Dynamic Yaw controller commands is about the same size as
# the misalignment it achieves, with the opposite sign, so FLORIS's yaw angle is the target yaw offset. The plots
# state both.

# %%
spacing = pair_table.loc["T03->T07", "spacing_m"]
view_model, _ = load_hot_floris_model(metadata_df)
view_model.set(layout_x=[0.0, spacing], layout_y=[0.0, 0.0])
fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for ax, misalignment in zip(axes, (0.0, -20.0, 20.0), strict=True):
    view_model.set(
        wind_directions=[270.0],
        wind_speeds=[8.0],
        turbulence_intensities=[0.06],
        yaw_angles=np.array([[-misalignment, 0.0]]),
    )
    plane = view_model.calculate_horizontal_plane(
        height=59.0, x_bounds=(-150, spacing + 250), y_bounds=(-150, 150), x_resolution=300, y_resolution=120
    )
    visualize_cut_plane(plane, ax=ax, min_speed=2.0, max_speed=8.5, cmap="viridis")
    for name, x in (("T03", 0.0), ("T07", spacing)):
        ax.annotate(name, (x, 60), color="white", fontweight="bold", ha="center")
    target = -misalignment + 0.0  # + 0.0 turns -0.0 into 0.0
    ax.set_title(f"T03 yaw misalignment {misalignment:+.0f}° (target yaw offset {target:+.0f}°)", fontsize=10)
    ax.set_ylabel("cross-stream [m]")
axes[-1].set_xlabel("downstream of T03 [m]")
fig.colorbar(axes[0].collections[0], ax=axes, label="wind speed [m/s]", shrink=0.6)
plt.show()

# %% [markdown]
# Now the full wind farm model. The plots show T07's power, and T03 and T07 together, by wind direction for three T03
# yaw misalignments. Yawing T03 moves T07's dip in power to one side. T03 gives up some of its own power to do this,
# so wake steering only pays where T07 gains more than T03 loses.

# %%
i03 = turbine_names.index("T03")
wd_sweep = np.arange(180.0, 240.5, 0.5)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for misalignment in (-20.0, 0.0, 20.0):
    yaw = np.zeros((len(wd_sweep), len(turbine_names)))
    yaw[:, i03] = -misalignment
    power = run_floris(
        fmodel,
        turbine_names=turbine_names,
        wind_speeds=np.full_like(wd_sweep, 8.0),
        wind_directions=wd_sweep,
        turbulence_intensities=np.full_like(wd_sweep, 0.06),
        yaw_angles=yaw,
    )
    label = f"T03 yaw misalignment {misalignment:+.0f}° (target yaw offset {-misalignment + 0.0:+.0f}°)"
    axes[0].plot(wd_sweep, power["T07"], label=label)
    axes[1].plot(wd_sweep, power["T03"] + power["T07"], label=label)
for ax, ylabel in zip(axes, ("T07 power [kW]", "T03 + T07 power [kW]"), strict=True):
    ax.axvline(pair_table.loc["T03->T07", "bearing_deg"], color="black", linestyle="--")
    ax.set_xlabel("wind direction [°]")
    ax.set_ylabel(ylabel)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
fig.suptitle("FLORIS, 8 m/s, TI 6%")
fig.tight_layout(rect=(0, 0.08, 1, 1))  # leave room below for the legend
plt.show()

# %% [markdown]
# ## 4. Check the method on T03 → T07 training data
#
# For each minute we give FLORIS:
#
# - the upstream turbine's nacelle wind speed, multiplied by a factor `k`
# - the upstream turbine's wind direction and TI
# - the upstream turbine's measured yaw misalignment (every other turbine is aligned with the wind)
#
# The nacelle wind speed is measured behind the rotor, so it is not the freestream wind speed. We correct for this
# with `k`, which is fitted so that FLORIS matches the upstream turbine's own mean power.
#
# The prediction is FLORIS's power for the downstream turbine and, for T03 → T07, its wind at the ZXTM's two beam
# positions on T07, projected onto each beam's line of sight as the LiDAR measures it.
#
# We'll run it on the scored minutes of the training data first, so we can compare it with the measurements.

# %%
pair = PAIRS_BY_NAME["T03->T07"]
train = read_parquet(data_dir / "train_T03_T07.parquet")
truth = training_truth_from_minutes(
    pair, minute_df=train, los_minutes=read_zxtm_minute_means(data_dir / "train_zxtm_minute_means.parquet")
)
mask = scored_minutes(truth)
print(
    f"{len(train):,} training minutes; {int(mask['power'].sum()):,} scored for power, "
    f"{int(mask['lidar'].sum()):,} for the LiDAR"
)
train[mask["power"]][
    [*FREE_STREAM_COLS, "upstream_power_kW", UPSTREAM_YAW_MISALIGNMENT_COL, "downstream_power_kW"]
].head()

# %%
floris_train = floris_predictions(train, pair, scored=mask["power"], fmodel=fmodel, turbine_names=turbine_names)
copy_train = copy_upstream_predictions(train)
pd.DataFrame(
    {"copy upstream": score_training(copy_train, truth=truth), "FLORIS": score_training(floris_train, truth=truth)}
).T

# %% [markdown]
# Below is measured against modelled T07 power on the scored minutes, then the T07 / T03 power ratio by wind direction
# for baseline (toggle off) and controlled (toggle on) minutes. Points are measured and lines are FLORIS.

# %%
scored = train[mask["power"]]
modelled = floris_train.loc[scored.index, "downstream_power_kW"]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].scatter(scored["downstream_power_kW"], modelled, s=3, alpha=0.3)
axes[0].plot([0, 2300], [0, 2300], color="black", linewidth=0.8)
axes[0].set_xlabel("measured T07 power [kW]")
axes[0].set_ylabel("FLORIS T07 power [kW]")
axes[0].set_aspect("equal")
for ax, (toggle, label) in zip(axes[1:], TOGGLE_LABELS.items(), strict=True):
    rows = scored[scored[f"upstream_toggle_{toggle}"]]
    measured = binned_median(
        rows["upstream_consensus_wind_direction_deg"],
        rows["downstream_power_kW"] / rows["upstream_power_kW"],
        bin_width=1,
    )
    model = binned_median(
        rows["upstream_consensus_wind_direction_deg"], modelled[rows.index] / rows["upstream_power_kW"], bin_width=1
    )
    ax.plot(measured.index, measured.to_numpy(), "o", label="measured")
    ax.plot(model.index, model.to_numpy(), label="FLORIS")
    ax.set_title(f"{label}: {len(rows):,} minutes")
    ax.set_xlabel("wind direction [°]")
    ax.set_ylabel("T07 / T03 power [-]")
    ax.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# The wake parameters here are FLORIS defaults and are not tuned to this site. Tuning the wake recovery to the
# training data is the obvious first improvement to try.
#
# Next is the ZXTM's left minus right (L-R) difference at 126 m by wind direction, measured and modelled. T07's yaw
# direction is not given for the T03 → T07 scoring periods, so we assume that T07 faces T03's wind direction.

# %%
lidar = train[mask["lidar"]]


def lr_pct(df: pd.DataFrame) -> pd.Series:
    left, right = df["zxtm_126m_left_los_ms"], df["zxtm_126m_right_los_ms"]
    return 100 * (left - right) / ((left + right) / 2)


fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (toggle, label) in zip(axes, TOGGLE_LABELS.items(), strict=True):
    rows = lidar[lidar[f"upstream_toggle_{toggle}"]]
    measured = binned_median(rows["upstream_consensus_wind_direction_deg"], lr_pct(rows), bin_width=1)
    model = binned_median(
        rows["upstream_consensus_wind_direction_deg"], lr_pct(floris_train.loc[rows.index]), bin_width=1
    )
    ax.plot(measured.index, measured.to_numpy(), "o", label="measured")
    ax.plot(model.index, model.to_numpy(), label="FLORIS")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"ZXTM L−R, {label}")
    ax.set_xlabel("wind direction [°]")
axes[0].set_ylabel("L−R [%]")
axes[0].legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Predict the scoring periods
#
# Now we repeat the same steps on the scoring-day inputs. For each upstream turbine we build its minute inputs from
# its 1 Hz data, fit `k` on the minutes of its periods, then predict each pair.
#
# Every minute needs a prediction, so a missing input is filled from the neighbouring minutes and a missing yaw
# misalignment is taken as zero.

# %%
submission = submission_template()
fitted_k = {}
inputs = {}
for wtg in UPSTREAM_WTGS:
    wtg_pairs = [p for p in PAIRS if p.upstream == wtg]
    minute_dfs = {
        (p.name, start): example.period_minute_df(p, start_dt=start, end_dt_excl=end, fastlog_dirs=fastlog_dirs)
        for p in wtg_pairs
        for start, end in p.periods
    }
    inputs.update(minute_dfs)
    fitted_k[wtg] = example.fit_k(
        minute_df=pd.concat(minute_dfs.values()), wtg=wtg, fmodel=fmodel, turbine_names=turbine_names
    )
    for p in wtg_pairs:
        df = pd.concat([minute_df for (name, _), minute_df in minute_dfs.items() if name == p.name])
        predictions = example.predict_pair(p, minute_df=df, k=fitted_k[wtg], fmodel=fmodel, turbine_names=turbine_names)
        value_cols = VALUE_COLS if p.lidar else VALUE_COLS[:1]
        submission.loc[df.index, value_cols] = predictions[value_cols].to_numpy()
pd.Series(fitted_k, name="k").to_frame()

# %% [markdown]
# As a check, here are the freestream inputs FLORIS was given at the start of the first T03 → T07 period:

# %%
first = PAIRS_BY_NAME["T03->T07"].periods[0][0]
inputs[("T03->T07", first)][[*FREE_STREAM_COLS, "upstream_power_kW"]].head()

# %% [markdown]
# ## 6. Write the submission
#
# We put the predictions into the rows of the sample submission and write `submission.csv`, which is the file to
# submit. It is the same file as the benchmark `floris_worked_example.csv` on the
# [leaderboard](https://www.kaggle.com/competitions/wakes-in-the-wild/leaderboard).

# %%
sample = pd.read_csv(data_dir / "sample_submission.csv")
result = fill_sample(sample, submission)
result.to_csv("submission.csv", index=False, lineterminator="\n")
print(f"wrote submission.csv: {len(result)} rows")
result.head()

# %% [markdown]
# The LiDAR columns are only predicted for T03 → T07, where T07 is the downstream turbine. Every row needs a number,
# so the other pairs' rows get 0 in those columns; they are not scored. A missing value anywhere else is an error.

# %%
result[result["pair"].str.endswith("T07")].head()

# %% [markdown]
# ## What to try next
#
# This example is deliberately simple. Some ideas for improving on it:
#
# - tune the wake recovery and deflection parameters to the training data, or try FLORIS's other wake models
# - model the difference in wind between the two turbines that is not caused by the wake (terrain effect)
# - use the ZXTM and ZX300 LiDAR data to describe the inflow, where available
# - use the ZXTM's other wind speeds — other heights and ranges, not just the two scored beams at hub height — to
#   check or refine the wake model
