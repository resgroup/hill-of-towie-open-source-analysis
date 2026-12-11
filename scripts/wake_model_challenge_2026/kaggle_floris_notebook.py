# %% [markdown]
# # Wakes in the Wild: FLORIS worked example
#
# A submission from the public [FLORIS](https://github.com/NatLabRockies/floris) model of Hill of Towie, built only
# from the upstream turbine's data, as a participant has it. The steps:
#
# 1. Install the repository and FLORIS
# 2. The wind farm and the four pairs
# 3. The FLORIS model, and how yaw misalignment deflects the wake
# 4. Check the method on T03 → T07 training data
# 5. Predict the scoring periods
# 6. Write the submission
#
# The method is the repository's
# [`example_submission.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/v0.5.4/scripts/wake_model_challenge_2026/example_submission.py);
# the [repository README](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/v0.5.4/scripts/wake_model_challenge_2026/README.md#worked-example-floris)
# has more detail. Wake parameters are FLORIS defaults: tuning them to the training data is the obvious next step.
#
# Turn on internet access in the notebook's settings: the notebook clones the repository and installs it with FLORIS.
# It takes about ten minutes.

# %%
import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path

COMPETITION = "wakes-in-the-wild"
REPO_URL = "https://github.com/resgroup/hill-of-towie-open-source-analysis"
REPO_REF = "v0.5.4"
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
# The install comes before pandas, numpy and matplotlib are imported, so the versions pip settles on are the ones
# in use.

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
# Turbine positions come from the open dataset's metadata (downloaded from Zenodo). Each arrow points from an
# upstream turbine to the downstream turbine in its wake.

# %%
metadata_df = unpack_local_meta_data()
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
# The model uses a generic 2.3 MW, 82 m turbine (no manufacturer curve is published) and FLORIS's default
# wake models.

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
# Hub-height flow behind T03 with T07 directly downstream, 8 m/s and TI 6%, drawn with the wind from the left. T03 is
# aligned, then given a yaw misalignment of -20° and +20°. FLORIS yaw angles are positive counter-clockwise seen from
# above, the opposite sign to the challenge's yaw misalignment.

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
    ax.set_title(f"T03 yaw misalignment {misalignment:+.0f}°", fontsize=10)
    ax.set_ylabel("cross-stream [m]")
axes[-1].set_xlabel("downstream of T03 [m]")
fig.colorbar(axes[0].collections[0], ax=axes, label="wind speed [m/s]", shrink=0.6)
plt.show()

# %% [markdown]
# In the full farm model: T07's power, and T03 and T07 together, by wind direction for three T03 yaw
# misalignments. Yaw misalignment deflects the wake to one side, so T07's dip moves; T03 gives up some power to it.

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
    label = f"T03 yaw misalignment {misalignment:+.0f}°"
    axes[0].plot(wd_sweep, power["T07"], label=label)
    axes[1].plot(wd_sweep, power["T03"] + power["T07"], label=label)
for ax, ylabel in zip(axes, ("T07 power [kW]", "T03 + T07 power [kW]"), strict=True):
    ax.axvline(pair_table.loc["T03->T07", "bearing_deg"], color="black", linestyle="--")
    ax.set_xlabel("wind direction [°]")
    ax.set_ylabel(ylabel)
axes[1].legend(loc="lower right")
fig.suptitle("FLORIS, 8 m/s, TI 6%")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Check the method on T03 → T07 training data
#
# Per minute, FLORIS gets the upstream turbine's nacelle wind speed times a factor `k`, its wind direction and TI,
# and its measured yaw misalignment; every other turbine is aligned. `k` is fitted so FLORIS matches the upstream
# turbine's own mean power. The prediction is FLORIS's power for the downstream turbine and, for T03 → T07, its
# flow sampled at the ZXTM's two beams on T07.
#
# Here it runs on the training minutes that are scored, so it can be compared with the measurements.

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
# Measured against modelled T07 power on the scored minutes, and the power ratio by wind direction on baseline
# (toggle off) and controlled (toggle on) minutes. Measured: points; FLORIS: lines.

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
    measured = binned_median(rows["wd"], rows["downstream_power_kW"] / rows["upstream_power_kW"], bin_width=1)
    model = binned_median(rows["wd"], modelled[rows.index] / rows["upstream_power_kW"], bin_width=1)
    ax.plot(measured.index, measured.to_numpy(), "o", label="measured")
    ax.plot(model.index, model.to_numpy(), label="FLORIS")
    ax.set_title(f"{label}: {len(rows):,} minutes")
    ax.set_xlabel("wind direction [°]")
    ax.set_ylabel("T07 / T03 power [-]")
    ax.legend()
fig.tight_layout()
plt.show()

# %% [markdown]
# The wake parameters here are FLORIS defaults, not tuned to this site: tuning the wake recovery to the training
# data, on baseline and on controlled minutes, is the obvious first improvement.
#
# The ZXTM's left-right difference at 126 m by wind direction, measured and modelled. The model assumes T07 faces
# T03's wind direction, because T07's yaw is not given for the T03 → T07 scoring periods.

# %%
lidar = train[mask["lidar"]]


def lr_pct(df: pd.DataFrame) -> pd.Series:
    left, right = df["zxtm_126m_left_los_ms"], df["zxtm_126m_right_los_ms"]
    return 100 * (left - right) / ((left + right) / 2)


fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, (toggle, label) in zip(axes, TOGGLE_LABELS.items(), strict=True):
    rows = lidar[lidar[f"upstream_toggle_{toggle}"]]
    measured = binned_median(rows["wd"], lr_pct(rows), bin_width=1)
    model = binned_median(rows["wd"], lr_pct(floris_train.loc[rows.index]), bin_width=1)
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
# The same steps on the scoring-day inputs, for each upstream turbine: build its minute inputs for each period
# from its 1 Hz data, fit `k` on its periods' minutes, then predict each pair. A missing input is filled from the
# neighbouring minutes (a missing yaw misalignment is taken as zero), because every minute needs a prediction.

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
# The freestream inputs FLORIS got at the start of the first T03 → T07 period:

# %%
first = PAIRS_BY_NAME["T03->T07"].periods[0][0]
inputs[("T03->T07", first)][[*FREE_STREAM_COLS, "upstream_power_kW"]].head()

# %% [markdown]
# ## 6. Write the submission

# %%
sample = pd.read_csv(data_dir / "sample_submission.csv")
result = fill_sample(sample, submission)
result.to_csv("submission.csv", index=False, lineterminator="\n")
print(f"wrote submission.csv: {len(result)} rows")
result.head()

# %% [markdown]
# The LiDAR columns are predicted only where T07 is downstream (T03 → T07). Every row needs a number, so the other
# pairs' rows get 0 there; those cells are not scored. A missing value anywhere else is an error.

# %%
result[result["pair"].str.endswith("T07")].head()
