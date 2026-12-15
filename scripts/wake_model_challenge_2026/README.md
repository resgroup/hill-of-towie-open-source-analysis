# Wakes in the Wild: the 1 Hz data, the `hot-open` package and worked examples

The challenge is described in full on its [Kaggle page](https://www.kaggle.com/competitions/wakes-in-the-wild):
the task, the turbine pairs and scoring periods and things worth knowing in the
[Overview](https://www.kaggle.com/competitions/wakes-in-the-wild/overview), the scored-minute filter, the metric
and the submission format in [Evaluation](https://www.kaggle.com/competitions/wakes-in-the-wild/overview/evaluation),
and the minute tables in [Data](https://www.kaggle.com/competitions/wakes-in-the-wild/data). Those pages and the
minute tables are all you need to take part.

This page is for going further:

- [Setup](#setup): installing the `hot-open` package;
- [Scoring yourself on training data](#scoring-yourself-on-training-data) exactly as the challenge is scored;
- [Writing a submission](#writing-a-submission) with the package;
- [The public datapack](#the-public-datapack) and [loading the 1 Hz data](#loading-the-1-hz-data), for other tags,
  other turbines or other averaging than the minute tables hold;
- [Scoring-day inputs](#scoring-day-inputs): the 1 Hz and LiDAR files the test tables were built from;
- [Tags that matter](#tags-that-matter) and [the ZXTM LiDAR on T07](#the-zxtm-lidar-on-t07) in detail;
- [Examples](#the-simplest-submission-copy-the-upstream-turbine): copying the upstream turbine and a
  [FLORIS worked example](#worked-example-floris), with their scores on the training data.

## Setup

Everything except the FLORIS worked example runs from the `hot-open` package, which needs Python 3.10 to 3.13:

```commandline
pip install hot-open
```

or, with [uv](https://docs.astral.sh/uv/), in a new project folder (name the Python version, or uv may pick one
that is too new):

```commandline
uv init --python 3.13
uv add hot-open
```

These instructions are for version 0.5.5 or later: earlier versions have an older scored-minute filter (other
wind direction windows, a wind speed range and another normal-operation rule for T11).

Everything a model needs that does not depend on the wake model is under `hot_open.wake_model_challenge`, so you
do not need a clone of this repository:

| Module | What it gives you |
|---|---|
| `scoring` | The pairs, periods and filter constants; `submission_template`, `write_submission`, `read_submission`; `score_training`, `score_training_by`, `score_training_10min`, `overall_score`. |
| `minute_data` | `scoring_minute_df`: one row per submission minute from the scoring-day inputs, with the freestream inputs, the upstream turbine's power and yaw misalignment (in the same `upstream_…` columns whichever turbine is upstream), and whether the minute passes the upstream part of the scored-minute filter. `lead=` and `trail=` add up to an hour of minutes before and after each period. `upstream_minute_df` does the same for any one period, and `minute_df_for_period` builds the minute table for any turbines over a period of any length. |
| `layout` | `turbine_xy`: turbine positions in metres, true north up; `aligned_wind_direction_and_distance` for a pair. |
| `zxtm` | `probe_points`: where the ZXTM values are measured, for any wake model to sample, and `probe_points_for_yaws` for many yaw directions (one per minute, say) in one frame; `los_magnitude`; the measured minute means, with `write_zxtm_minute_means` and `read_zxtm_minute_means` to save and reload them. |
| `truth` | `training_truth`: the measured values for a pair and period in the datapack, for `score_training`. `training_truth_from_minutes`: the same from a minute table you have already loaded. `training_truth_10min`: the same at 10 minutes, for a downstream turbine with no 1 Hz power. |

`hot_open` keeps its files in three folders, by default under `~/temp/hill-of-towie-open-source-analysis/`. Set
these environment variables, or put them in a `.env` file where you run from, to move them:

| Variable | What it holds |
|---|---|
| `HOT_OPEN_DATA_DIR` | The datapack. Files are downloaded from Zenodo into it when first needed. |
| `HOT_OPEN_CACHE_DIR` | Caches of loaded data; safe to delete. |
| `HOT_OPEN_OUTPUT_DIR` | Script outputs. |
| `HOT_OPEN_FILESTORE_DIR` | An existing datapack fastlog `Filestore` folder, if it is not under the data folder. |

The FLORIS worked example is not in the package. It lives in this folder of the repository, together with
its FLORIS input files in [`floris_inputs/`](https://github.com/resgroup/hill-of-towie-open-source-analysis/tree/main/scripts/wake_model_challenge_2026/floris_inputs), and needs a clone to run.

The Kaggle minute tables are parquet files that need only pandas and pyarrow. The examples read them with the
package's `read_parquet`, which is `pandas.read_parquet` made safe on Python 3.13, where reading a local file
the plain way can hang as the interpreter exits.

## Scoring yourself on training data

To score a model on a Kaggle training table as the challenge is scored, build the truth from the table, which
reads no other data:

```python
from pathlib import Path

import pandas as pd
from hot_open.parquet_io import read_parquet
from hot_open.wake_model_challenge.scoring import PAIRS_BY_NAME, VALUE_COLS, score_training
from hot_open.wake_model_challenge.truth import training_truth_from_minutes
from hot_open.wake_model_challenge.zxtm import read_zxtm_minute_means

train = read_parquet("train_T03_T07.parquet")
truth = training_truth_from_minutes(
    PAIRS_BY_NAME["T03->T07"],
    minute_df=train,
    # T03 -> T07 only; without it the ZXTM is read from the datapack, downloading it if need be
    los_minutes=read_zxtm_minute_means(Path("train_zxtm_minute_means.parquet")),
)
predictions = pd.DataFrame(index=truth.index, columns=list(VALUE_COLS), dtype=float)
# fill predictions["downstream_power_kW"] and, for T03 -> T07, the two LOS columns from your model
score_training(predictions, truth=truth)
```

`read_zxtm_minute_means` reads the ZXTM file with (range, height, side) tuple columns, as `load_zxtm_minute_df`
gives them; `read_parquet` keeps the flat `<range>|<height>|<side>` names.

You can also build the truth for any pair and period in the public datapack straight from the 1 Hz data.
`training_truth` uses the same minute averaging, direction smoothing and normal-operation rules as the scorer:

```python
import pandas as pd
from hot_open.wake_model_challenge.scoring import PAIRS_BY_NAME, VALUE_COLS, score_training
from hot_open.wake_model_challenge.truth import training_truth

truth = training_truth(
    PAIRS_BY_NAME["T03->T07"],
    start_dt=pd.Timestamp("2026-02-20 00:00", tz="UTC"),
    end_dt_excl=pd.Timestamp("2026-02-20 04:20", tz="UTC"),
)
```

`score_training` returns a dict keyed by upstream turbine: `power_rmse_T03` and `power_minutes_T03` for each pair
scored, and for T03 → T07 also `lr_rmse_pct_points`, `lidar_minutes` and `lidar_blocks`. These are the RMSE
terms, not the score. `overall_score` (also in `scoring`) turns terms into the challenge score. It needs all four
(T03, T11 and T07 power, and L−R) and raises an error naming a missing one, so on training data score each pair on
its own and merge the dicts: `overall_score({**terms_t03, **terms_t11, **terms_t04})`, where T07's term comes from
T07 → T04 alone.

- **For a power-only model**, leave out the LOS columns (or leave them empty): only the power terms are scored.
- **The period can be months long**, but `training_truth` only builds truth for the datapack period and raises for
  one that ends after it.
- **Toggle-on and toggle-off minutes separately.** The truth has no toggle column. Load the minute table once with
  the toggle tag (see [Loading the 1 Hz data](#loading-the-1-hz-data)), or use a Kaggle training table, which has
  the toggle columns, and build the truth from it with `training_truth_from_minutes`, which does not read the
  fastlog again (calling `training_truth` as well would, because the cache is keyed by the list of tags):

  ```python
  from hot_open.wake_model_challenge.scoring import score_training_by

  pair = PAIRS_BY_NAME["T03->T07"]
  truth = training_truth_from_minutes(pair, minute_df=minutes)
  toggle_on = minutes["upstream_toggle_on"]
  score_training(predictions[toggle_on], truth=truth[toggle_on])  # the toggle-on minutes alone
  score_training_by(predictions, truth=truth, by=toggle_on)  # {True: terms, False: terms}
  ```

  `score_training_by` scores each group of minutes on its own and returns the terms per label. The labels can be
  anything with one value per row of the truth: a flag, the month, a wind speed bin. `False` above is every minute
  that is not toggle-on throughout, mixed minutes included; `upstream_toggle_off` marks the minutes that are
  toggle-off throughout.
- **If you already have the ZXTM minute means** from `zxtm.load_zxtm_minute_df`, pass them as `los_minutes=` and
  `training_truth_from_minutes` reads nothing at all.

### T07 → T08

`training_truth` needs 1 Hz data from both turbines of the pair, so it works for T03 → T07, T11 → T14 and
T07 → T04. T08 has no 1 Hz power in the datapack. For T07 → T08, `training_truth_10min` (or
`train_T07_T08_10min.parquet` on Kaggle) gives T08's 10-minute SCADA power beside 10-minute means of T07's values.
Whether T08 operated normally is not known at that resolution, so the challenge's per-minute power term cannot be
computed for this pair. `score_training_10min` gives an approximate check instead: the same capped error on
10-minute means, over the blocks where at least 8 of the ten minutes pass T07's part of the scored-minute filter
and T08 makes power.

```python
from hot_open.parquet_io import read_parquet
from hot_open.wake_model_challenge.scoring import score_training_10min

truth_10min = read_parquet("train_T07_T08_10min.parquet")  # or training_truth_10min(...)
# minute_predictions: your model's per-minute predictions for T07 -> T08, indexed by UTC minute
predictions_10min = minute_predictions[["downstream_power_kW"]].resample("10min").mean()
score_training_10min(predictions_10min, truth_10min=truth_10min)
```

It returns `power_rmse_10min_T07` and `power_blocks_10min_T07`. `resample("10min").mean()` averages a block
over the minutes that have a prediction, without a warning. `score_training_10min` needs a finite value for
every block it scores and ignores the others, so only a scored block with no predicted minute at all is an
error. `training_truth_10min` takes a minute table you have already loaded as `minute_df=`.

## Writing a submission

From the Kaggle `test.parquet`:

```python
from pathlib import Path

from hot_open.parquet_io import read_parquet
from hot_open.wake_model_challenge.scoring import submission_template, write_submission

test = read_parquet("test.parquet")
minutes = test[test["in_period"]]  # same rows, in the same order, as the template
submission = submission_template()  # one row per minute, indexed by UTC time, with row_id and pair filled in
submission["downstream_power_kW"] = ...  # your model, from minutes (and test, for lagged inputs)
# the T03 -> T07 rows also need both LOS speeds, finite and not negative, or the file is refused
submission["zxtm_126m_left_los_ms"] = ...
submission["zxtm_126m_right_los_ms"] = ...
write_submission(submission, Path("submission.csv"))  # validates, then writes
```

A training table is one unbroken run of minutes, while `test.parquet` stacks the ten periods, each with its hour
either side, so lagged and rolling inputs need a group in the test table and none in a training table:

```python
train["upstream_power_10min_kW"] = train["upstream_power_kW"].rolling(10, center=True, min_periods=5).mean()
test["upstream_power_10min_kW"] = (
    test.groupby("period_start")["upstream_power_kW"]
    .rolling(10, center=True, min_periods=5)
    .mean()
    .droplevel("period_start")
)
```

To check a file before sending it:

```python
from pathlib import Path
from hot_open.wake_model_challenge.scoring import read_submission

read_submission(Path("submission.csv"))  # raises ValueError with the reason if it is not valid
```

The blank template CSV is also installed with the package, at `hot_open.wake_model_challenge.scoring.TEMPLATE_PATH`.
Extra columns are ignored by the package's scorer.

The Kaggle tables' timestamps are stored at microsecond resolution. With pandas 2 the package's own tables are at
nanosecond resolution: the instants are the same and the tables align, but a strict comparison of the two
(`Series.equals`, `assert_frame_equal`, or comparing `asi8` values) reports a difference. With pandas 3 the
challenge's minute tables are at microsecond resolution too, but the LiDAR loaders (`load_zx_lidar_10min_data` and
`load_zxtm_minute_df`) still give nanoseconds: use `as_unit("us")` before comparing or intersecting their index
with a Kaggle table's. `uv add hot-open` in a new project gives pandas 3, while the repository's own environment,
which the worked examples run in, has pandas 2.

## The public datapack

[Hill of Towie open dataset v2.2.0](https://zenodo.org/records/25017004) on Zenodo. Its `README.md` and
`Hill_of_Towie_data_dictionary.md` describe every file and column; read the dictionary's sections on reference
frames and on the fastlog. The parts that matter here:

- `turbine_fastlog.zip`: about 1 Hz turbine data for 2026-01-01 to 2026-04-30. All 21 turbines have the five
  Dynamic Yaw (DY) controller tags; T01, T02, T03, T04, T05, T07, T11, T13 and T14 also have 15 turbine tags
  (power, wind speed, yaw position and so on). T08 has no 1 Hz power; its power is in the 10-minute SCADA.
- `lidar_data.zip`: the ZXTM nacelle LiDAR on T07 (unit 5060), 2025-12-12 to 2026-04-30, and a ZX300 ground LiDAR.
- `2016.zip` … `2026.zip`: 10-minute SCADA for every turbine, to 2026-04.
- `Hill_of_Towie_turbine_metadata.csv`: turbine positions. No manufacturer power or thrust curve is published; the
  worked example uses a generic one (`floris_inputs/swt_2_3_82_generic.yaml`).

The loaders in this repository download what they need from Zenodo on first use (several GB for the fastlog).

The wake steering toggle is the tag `computed_driver_post_processed_toggle_state`: 1 when the Dynamic Yaw (DY)
controller is active (controlled, wake steering enabled) and 0 when it is not (baseline).

### Loading the 1 Hz data

To read either the datapack fastlog or the scoring-day inputs at 1 Hz:

```python
import pandas as pd
from pathlib import Path
from hot_open.fastlog_helpers import load_hot_fl_data

fl_df = load_hot_fl_data(
    data_dir=Path("<scoring inputs>/turbine_fastlog/Filestore"),
    wtg_numbers=[3],
    start_dt=pd.Timestamp("2026-09-01 00:00", tz="UTC"),
    end_dt_excl=pd.Timestamp("2026-09-01 04:40", tz="UTC"),
    extra_tags=[
        "computed_core_post_processed_consensus_wind_direction_true_degrees",
        "computed_driver_pre_processed_yaw_direction_true_degrees",
    ],
)
fl_df["T03"]["ActPower_Value"]
```

The result has a `(turbine, tag)` column MultiIndex on a 1 s UTC index; the turbine tags lose their `Wtc_TDI_`
prefix. Log-on-change tags are forward-filled, but not across a pause in logging. Start a load at midnight if
you need the status tags: they always have a value there. The loader caches by turbine and day and not by folder, so
use a separate cache directory (`HOT_OPEN_CACHE_DIR`) if you ever keep two different copies of the same
turbine-day. The first load of a turbine-day with every tag takes about a minute; after that it comes from the
cache. Pass `tags=[...]` to load only the tags you need, which is several times quicker. Power and wind speed are
always read behind the scenes, because forward-filling stops while they are not logging, so a tag has the same
values whatever other tags you load it with.
The cache is also keyed by the list of tags, so loading a turbine-day again with a different list of tags
(adding the toggle tag, say) reads it from the raw files again.

For months of training data, use `minute_data.minute_df_for_period` (or `truth.training_truth`, which calls it).
It loads only the six tags the minute table needs, in blocks of a week so that months fit in memory, and gives
exactly the minute values of the Kaggle tables. Some turbine-days in the datapack have no turbine tags (T11 on
2026-03-01, for one): a day like that raises an error unless you pass `allow_missing_days=True`, which leaves the
turbine's values empty there. `training_truth` and `training_truth_10min` always do that.

```python
import pandas as pd
from hot_open.wake_model_challenge.minute_data import TOGGLE_COL, minute_df_for_period, pair_minute_df
from hot_open.wake_model_challenge.scoring import PAIRS_BY_NAME

minutes = minute_df_for_period(
    ["T03", "T07"],
    free_stream_wtg="T03",
    start_dt=pd.Timestamp("2026-01-01", tz="UTC"),
    end_dt_excl=pd.Timestamp("2026-05-01", tz="UTC"),
    extra_tags=[TOGGLE_COL],  # adds the toggle-on and toggle-off columns
    allow_missing_days=True,
)
minutes = pair_minute_df(minutes, pair=PAIRS_BY_NAME["T03->T07"])
```

`minute_df_for_period` names each turbine's columns after the turbine (`T03_power`, `T07_power`, …).
`pair_minute_df` renames a pair's two turbines by role instead (`upstream_power_kW`, `downstream_power_kW`,
`upstream_yaw_misalignment_deg`, …), the names of the Kaggle tables and the truth, and adds `upstream_scored`.
Of the `extra_tags`, only the toggle tag makes columns. Any other tag is loaded but does not appear in the minute
table; read it with `load_hot_fl_data` if you want it.

**Budget time for the first load.** Loading January to April for one pair can take tens of minutes, depending on
the machine and the disk; a second run comes from the cache. For T03 → T07, `training_truth` also reads the ZXTM,
which adds a few minutes. Nothing is printed while it runs unless you turn on logging
(`logging.basicConfig(level=logging.INFO)`), which gives a line per week.

- **Load only the days you need.** A pair's scored wind direction window is rare for some pairs. To find the days
  worth loading, load the upstream turbine's consensus wind direction alone, which takes about a second per
  turbine-day: `load_hot_fl_data(data_dir=..., wtg_numbers=[3], start_dt=..., end_dt_excl=..., tags=[WD_COL])` with
  `WD_COL` from `minute_data` and `data_dir` the datapack's `Filestore` folder (`hot_open.settings.get_filestore_dir()`).
  Do not pick days from the 10-minute SCADA nacelle position (`wtc_NacelPos_mean`): it is in the turbine's own
  north frame rather than true north.
- **How much there is.** In January to April there are roughly 11,500 minutes that pass the scored-minute filter
  for T03 → T07, 14,000 for T11 → T14 and 2,600 for T07 → T04, which has little wind from its window in
  those months. T07 → T08 has 10-minute data only.
- **A warning at the end of the datapack.** A load with `end_dt_excl` of 2026-05-01 logs
  `has no fastlog file for ... (2026-05-01)`. The loader looks ten minutes past the end of each load, and there is
  no data after April. Nothing is lost. `load_zxtm_minute_df` does the same, and so does `training_truth` for
  T03 → T07 without `los_minutes`: `... fastlog files not found in .../timeseries/5060, e.g.
  Wind_ZTM5060@Y2026_M05_D01.parquet`. Those are ZXTM files, and nothing is lost either. The same message, with a
  count such as `80 of 86 fastlog files not found`, comes from a `load_zxtm_minute_df` call on the scoring-day
  inputs that spans days without a scoring period: those inputs hold only the periods' days. Load each period
  on its own to avoid it.
- **The 10-minute SCADA loaders** (`load_hot_10min_data`) index each row by the start of its 10 minutes, whichever
  convention the raw file uses.

You can also read the tag files yourself. Each is a parquet file with one value
column named after the tag and a time index in UTC without a time zone. The index is called `TimeStamp` in the
`Wtc_TDI_*` files and `timestamp` in the `computed_*` files. The files are not at 1 Hz: a tag is logged when it
changes, so power has several samples a second and a status tag may have one a day. If you build minute values
this way, check them against `make_minute_df` on a day or two, so that your training features match the ones
you will compute for the scoring days.

## Scoring-day inputs

The scoring-day inputs are the `scoring_day_inputs` folder on the
[challenge's Kaggle Data page](https://www.kaggle.com/competitions/wakes-in-the-wild/data). The test tables were
built from them, so you only need them for tags or averaging that the tables do not hold.

Two folders and a `README.md` that lists what they hold. The first is `turbine_fastlog/Filestore/FL/HOT/<station number>/<date>/`, in the same layout and file
format as the datapack fastlog. It holds the upstream turbine's files for its own periods: T03 (station 2304512) for the
T03 → T07 days, T11 (2304520) for the T11 → T14 days and T07 (2304516) for the T07 → T08 and T07 → T04 days.
The station number is the turbine number plus 2304509.

- The folders hold whole days of the upstream turbine, not just the period: every day a period falls on, the day
  before and the day after.
- Each of those days has all 15 turbine tags and two of the DY tags: the consensus wind direction and the
  measured yaw direction.
- The neighbouring days are there because most tags are logged only when they change. The day before is needed to
  know a tag's value at midnight, and the day after makes a load that runs a few minutes past midnight complete.
- **The other three DY tags are not included.** The toggle, the wake steering yaw offset and the yaw target are
  left out: the wake responds to the achieved yaw misalignment, not to the target yaw offset.

The second folder, `lidar_data/timeseries/<unit>/`, is in the layout of the datapack's `lidar_data` and holds
LiDAR data on the inflow of two of the upstream turbines. The files are whole UTC days: every day that a period,
or the hour either side of it, falls on.

- **The ZXTM on T07 (unit 5060) for the T07 → T08 and T07 → T04 periods**, high-resolution and 10-minute files.
  T07 is the upstream turbine in these periods, so the ZXTM measures T07's inflow, and it gives a wind
  speed that does not depend on T07's nacelle anemometer. T07's yaw direction is in the fastlog for these days, so
  you know where the ZXTM points. The ZXTM turns with the nacelle, so its left-right difference changes with
  T07's yaw misalignment as well as with the wind: compare its range in the scoring periods with the training
  data before you rely on it.
  `load_zx_lidar_10min_data` with `lidar_unit_id="5060"` reads the ZXTM's 10-minute files, which are not in the
  Kaggle tables. Their `Wind Yaw Misalignment` columns (for example
  `FD Wind Yaw Misalignment (deg) at 208m`) have the opposite sign to the [yaw misalignment](#tags-that-matter) used
  here. In the training data T07 hardly misaligns, so the two only track each other once T07 is clearly off the wind.
  Each row is indexed by the start of its 10 minutes. Use `remove_bad_values=True` (0.5.3 or later): values from 9987
  to 9999 are ZX's sentinels for bad data (the datapack's data dictionary lists them), and the loaders empty them.
  In the ZXTM's 10-minute files the PDAC columns hold 9988 and 9989, and other columns 9991 and 9999.
  These files are the ZXTM's own 10-minute averages. The ZXTM minute means in the Kaggle tables are built
  by the package from its high-resolution files, and are what the T03 → T07 LOS columns are scored on.
- **The ZX300 ground LiDAR (unit 2428) for the T11 → T14 periods**, 10-minute files. Besides the numeric
  columns, `load_zx_lidar_10min_data` returns four text columns (`Time and Date`, `Info. Flags`, `Status Flags`,
  `GPS`) that the Kaggle table leaves out.

```python
from pathlib import Path

import pandas as pd
from hot_open.lidar_helpers import load_zx_lidar_10min_data
from hot_open.wake_model_challenge.zxtm import load_zxtm_minute_df

lidar_dir = Path("<scoring inputs>/lidar_data")
zxtm_minutes = load_zxtm_minute_df(
    start_dt=pd.Timestamp("2026-10-10 19:00", tz="UTC"),
    end_dt_excl=pd.Timestamp("2026-10-11 01:00", tz="UTC"),
    lidar_dir=lidar_dir,
)
zx300 = load_zx_lidar_10min_data(
    data_dir=lidar_dir,
    lidar_unit_id="2428",
    start_dt=pd.Timestamp("2026-06-11 01:00", tz="UTC"),
    end_dt_excl=pd.Timestamp("2026-06-11 07:30", tz="UTC"),
    remove_bad_values=True,
)
```

`scoring_minute_df` builds the test table's rows from the turbine fastlog folder:

```python
from pathlib import Path

import pandas as pd
from hot_open.wake_model_challenge.minute_data import scoring_minute_df

fastlog_dirs = [Path("<scoring inputs>/turbine_fastlog/Filestore")]
minutes = scoring_minute_df(fastlog_dirs=fastlog_dirs)  # the submission's rows, in the template's order
with_lead = scoring_minute_df(fastlog_dirs=fastlog_dirs, lead=pd.Timedelta(minutes=5))  # 5 minutes before each period
```

With `lead=` or `trail=` the `in_period` column marks the submission minutes and `period_start` the period, as in
`test.parquet`.

## Tags that matter

| Tag | Meaning | In scoring inputs |
|---|---|---|
| `Wtc_TDI_ActPower_Value` | Active power, kW. | yes |
| `Wtc_TDI_AcWindSp_AcWindSp` | Nacelle anemometer wind speed, m/s. Behind the rotor, so not the freestream wind speed. | yes |
| `Wtc_TDI_AcWindDr_Value` | Wind direction from the turbine's own wind sensor, in the turbine's own north frame, not true north. | yes |
| `Wtc_TDI_AcWindDr_Source` | Which wind direction sensor is active. Values 1 and 2 occur. | yes |
| `Wtc_TDI_YawPos_Value` | Yaw position in the turbine's own north frame, not true north. | yes |
| `Wtc_TDI_YawExec_YawExec` | Yaw drive command, a string: typical values include `Stop`, `YawCW` and `YawCCW`. | yes |
| `Wtc_TDI_MainSRpm_Value` | Main shaft speed, rpm. | yes |
| `Wtc_TDI_PitcPosA_Value`, `B`, `C` | Blade pitch angles, degrees. | yes |
| `computed_core_post_processed_consensus_wind_direction_true_degrees` | The DY controller's estimate of the wind direction at this turbine, drawing on several turbines. Degrees clockwise from true north, direction the wind comes from. | yes |
| `computed_driver_pre_processed_yaw_direction_true_degrees` | Measured yaw direction (where the rotor faces), true north. | yes |
| `Wtc_TDI_PowerRef_PowerRef` | Power reference (active power setpoint), kW. | yes |
| `Wtc_TDI_ReactPwr_Value` | Reactive power, kVAr. | yes |
| `Wtc_TDI_ActLimit_Power` | Active power limit, kW. 2,300 or more when the turbine is not limited. | yes |
| `Wtc_TDI_PowerRed_PowerRed` | 1 while the turbine is reducing power, else 0. | yes |
| `Wtc_TDI_GenState_GenState` | Generator state; `LargeOnGrd` in normal production. Not used by the scorer or by `make_minute_df`. | yes |
| `computed_core_post_processed_core_wake_steering_offset_degrees` | Wake steering yaw offset the controller computes. Positive is counter-clockwise seen from above. Zero when it wants no steering. It is computed on toggle-off minutes too, but only acted on when the toggle is on. | no |
| `computed_driver_post_processed_yaw_target_degrees` | Yaw target including the wake steering yaw offset. In the turbine's own north frame, not true north. | no |
| `computed_driver_post_processed_toggle_state` | 1 when the DY controller is active (controlled), 0 when it is not (baseline). | no |

Tags ending `_true_degrees` are relative to true north: the controller constantly refines each turbine's north
calibration over time, to correct jumps or drifts in the turbine's own north reference. Turbine frame tags
(`YawPos_Value`, `AcWindDr_Value`, the yaw target) are in the turbine's own north frame.

**Yaw misalignment** here means yaw direction minus consensus wind direction, wrapped to ±180°: it is the achieved
yaw offset. It is positive when the rotor is turned clockwise (seen from above) from the wind, which deflects the
wake to the left, looking downwind. The wake steering yaw offset tag has the opposite sign convention (positive
counter-clockwise, as in FLORIS), so a target offset of +10° shows up as a misalignment of about −10°, and the
achieved yaw follows the target through the turbine's normal discrete yaw movements. `hot_open.wake_model_challenge.minute_data.make_minute_df` computes the
per-minute misalignment this way.

## The ZXTM LiDAR on T07

The ZXTM is a continuous-wave LiDAR on T07's nacelle. It scans a cone of 15° half-angle around T07's rotor axis
and turns with the nacelle, so where it looks depends on T07's yaw direction, which you do not have in the
T03 → T07 periods and which will not be released for them: you have to assume where the ZXTM points. T07 applies
no yaw offsets in the T03 → T07 periods, so it follows the wind with its normal yaw control; the FLORIS example assumes T07
faces T03's wind direction. Geometry, as confirmed by ZX Lidars and coded in `hot_open.wake_model_challenge.zxtm`:

- The cone axis is horizontal (the instrument corrects for tilt and roll) and starts at the optical head, 3.2 m
  above hub height and 0.8 m behind the rotor plane.
- `Range (m)` is distance along the cone axis. At the 126 m range the scan circle has a radius of 33.8 m and is
  125.2 m in front of the rotor, which is 264 m (3.2 D) downstream of T03 when T07 faces it.
- Each row gives a `Left` and a `Right` LOS speed at five heights above ground ("rotor segment heights"). The
  values to predict are at range 126 m, segment height 59.0 m: datapack columns
  `Left LOS Speed (m/s) at Rotor Segment Height 59.0m` and the `Right` equivalent, in rows with `Range (m)` equal
  to 126. The scan circle at 126 m does not reach down to the lowest segment height, 26.2 m, so that column is
  empty at this range (78 minutes have a value in January to April). At the shorter ranges the circle is smaller,
  and these segment heights are empty in almost every minute: 26.2, 42.6 and 91.8 m at 48 m and 64 m; 26.2 and
  91.8 m at 85 m. (The data dictionary calls the range the distance "along the beam axis"; it means this cone axis.)
- An LOS speed is the wind speed component along the beam, about 15° off the axis, reported as a magnitude.
  Plot the measured L−R against wind direction in the datapack to see where the wake crosses from one beam to the
  other.
- The ZXTM measures one range at a time, about 5 s at each of its six ranges in turn (10, 48, 64, 85, 126 and
  208 m; the minute tables leave out 10 m), so the 126 m range is
  measured for only about 10 s of each minute, in about two stays. Each high-resolution (`Wind_` file) row is a rolling
  mean of about 3 s of scans, so the rows of one stay are near copies of each other, and the first row of a stay
  is usually flagged invalid.
- The minute mean averages stays, not rows: each stay's value is the mean of its valid rows, it belongs to the
  minute holding its midpoint, and a minute with fewer than two valid stays is left empty
  (`hot_open.wake_model_challenge.zxtm.zxtm_minute_means`).

## The simplest submission: copy the upstream turbine

[`copy_upstream_submission.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/copy_upstream_submission.py) writes the same submission as the Kaggle
`sample_submission.csv` from the scoring-day inputs, with the installed package alone. All of it:

```python
from pathlib import Path

from hot_open.wake_model_challenge.minute_data import scoring_minute_df
from hot_open.wake_model_challenge.scoring import submission_template, write_submission

minutes = scoring_minute_df(fastlog_dirs=[Path("<scoring inputs>/turbine_fastlog/Filestore")])
submission = submission_template()  # same rows, in the same order, as minutes
submission["downstream_power_kW"] = minutes["upstream_power_kW"].fillna(0.0)
submission["zxtm_126m_left_los_ms"] = minutes["upstream_nacelle_wind_speed_ms"].fillna(0.0)
submission["zxtm_126m_right_los_ms"] = minutes["upstream_nacelle_wind_speed_ms"].fillna(0.0)
write_submission(submission, Path("submission.csv"))  # validates, then writes
```

The first run takes a minute or two to read the scoring-day inputs, depending on the machine and the disk.
[`kaggle_copy_upstream_notebook.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/kaggle_copy_upstream_notebook.py) does the same from the Kaggle tables, with pandas alone, after a tour of the training data with plots.

## Worked example: FLORIS

[`example_submission.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/example_submission.py) writes a valid submission from the public
[FLORIS](https://github.com/NatLabRockies/floris) model in this folder. It is a starting point and a format check, not a
strong entry. Per minute it takes the freestream inflow from the upstream turbine (nacelle wind speed times a fitted
factor `k`, consensus wind direction, and a turbulence intensity from the 1 Hz wind speed), gives the upstream
turbine its measured yaw misalignment and reads off the downstream turbine's power. FLORIS takes yaw angles
positive counter-clockwise seen from above, so it gets the negative of the yaw misalignment. For T03 → T07 it
samples the modelled flow at the two ZXTM beam positions, assuming T07 faces T03's wind direction. Wake parameters
are FLORIS defaults. `upstream_nacelle_ti` is clipped to 0.03 to 0.30 before it is given to the model. A missing freestream input is
filled from the neighbouring minutes and a missing yaw misalignment is taken as zero; the log says how many
minutes of each it filled.

```commandline
uv sync --group wake-model-challenge
uv run python -m scripts.wake_model_challenge_2026.example_submission --fastlog-dir "<scoring inputs>/turbine_fastlog/Filestore"
```

It needs a clone of the repository: run it from the repository root. Add any other packages your own method needs
with `uv add`. [`kaggle_floris_notebook.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/kaggle_floris_notebook.py) runs it in a Kaggle notebook.

It writes `example_submission/submission.csv` under the output directory (`HOT_OPEN_OUTPUT_DIR`), or the file
given with `--out`, and takes a few minutes.

The factor `k` is fitted so the model matches the upstream turbine's own power, on the minutes being predicted:
`example_submission.py` fits it on the scoring periods' upstream minutes. That corrects the nacelle
anemometer for the upstream turbine, but it does not mean the downstream prediction improves: on the training
night of 2026-02-20 a fitted `k` made the T07 power error larger than `k` = 1. Check a choice like this with
`score_training` before relying on it.

[`baseline_training_scores.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/baseline_training_scores.py) scores this example's method and the copy of the
upstream turbine with `score_training` on the datapack, January to April 2026, for the three pairs whose
downstream turbine has 1 Hz power. Both are scored on the same minutes, with `k` fitted on the upstream turbine as in
the example, but on each pair's own minutes, so T07 gets one `k` for T07 → T04 and another for T07 → T08. Like the
example it needs the clone and `uv sync --group wake-model-challenge`. With
`--kaggle-dir <folder>` it reads the Kaggle minute tables and takes 3 to 15
minutes, depending on the machine; without it, it loads the 1 Hz data first. Either way it needs the turbine
positions: if the datapack is not there it downloads the turbine metadata and the datapack's other small files
(11 files, 3 MB) from Zenodo into the data directory.

| Pair | Baseline | Power RMSE | Scored minutes | L−R RMSE | Scored blocks |
|---|---|---|---|---|---|
| T03 → T07 | copy upstream | 0.414 | 11,634 | 38.8 pp | 847 |
| T03 → T07 | FLORIS example | 0.415 | 11,634 | 23.5 pp | 847 |
| T11 → T14 | copy upstream | 0.396 | 13,912 | - | - |
| T11 → T14 | FLORIS example | 0.325 | 13,912 | - | - |
| T07 → T04 | copy upstream | 0.361 | 2,605 | - | - |
| T07 → T04 | FLORIS example | 0.280 | 2,605 | - | - |

These are the RMSE terms before they are divided by 0.4 and 20 (pp is percentage points). The FLORIS example is
better than the copy on T11 → T14, T07 → T04 and L−R, where the copy has no left-right difference at all. On
T03 → T07 power the two are level. The scored window, 194° to 224°, spans the wake: towards 224°
T07 is out of T03's wake and in the training data makes as much power as T03 or more, so the wind at the two
turbines differs by more than the wake. A model of the T03 wake alone does not hold that difference, and it is
worth modelling.

For T07 → T08 the script prints a second table from `score_training_10min`, the approximate 10-minute check. The
FLORIS example is run on every minute of a block and averaged to 10 minutes:

| Pair | Baseline | 10-minute power RMSE | Scored blocks |
|---|---|---|---|
| T07 → T08 | copy upstream | 0.403 | 657 |
| T07 → T08 | FLORIS example | 0.199 | 657 |

This is not comparable with the per-minute RMSE of the other pairs: 10-minute means are smoother than minutes.

The other scripts show the model against measurements in the datapack period, on the night of 2026-02-20:

- [`hot_floris.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/hot_floris.py): the shared model, inputs and filters.
- [`toggle_off_t07.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/toggle_off_t07.py): fits `k` on T03 and predicts T07 power on baseline (toggle-off) minutes.
- [`toggle_on_t07.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/toggle_on_t07.py): the same with T03's measured yaw misalignment on wake steering (toggle-on) minutes.
- [`zxtm_probes_t07.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/zxtm_probes_t07.py): modelled against measured ZXTM LOS speeds.
