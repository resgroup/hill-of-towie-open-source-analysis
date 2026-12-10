# Hill of Towie wake steering challenge: participant instructions

Hill of Towie (HOT) is a 21-turbine wind farm in Scotland where some turbines steer their wakes away from a
downstream neighbour by yawing off the wind. The challenge is to predict what a downstream turbine does (and
where there is LiDAR in the wake, what the wind speed is) from its upstream neighbour's data. For two of the
upstream turbines, T07 and T11, you also get LiDAR measurements of the wind arriving at them.

## The task

Each scoring case is a pair: an **upstream turbine** and a **downstream turbine** in its wake. For each of ten
scoring periods you are given 1 Hz data from the pair's upstream turbine and nothing from any other turbine. For
the three pairs with T07 or T11 upstream you are also given LiDAR data on the wind arriving at the upstream
turbine, to use as an input if you want it (see [Scoring-day inputs](#scoring-day-inputs)):

| Upstream turbine | Pairs | Scoring-day inputs |
|---|---|---|
| T03 | T03 → T07 | T03's 1 Hz data |
| T11 | T11 → T14 | T11's 1 Hz data and the ZX300 ground LiDAR near T11 (wind speed and direction at eleven heights) |
| T07 | T07 → T08, T07 → T04 | T07's 1 Hz data and the ZXTM nacelle LiDAR on T07, which looks at T07's inflow |

For every minute of every period, predict:

- the minute-mean power of the pair's **downstream turbine**, in kW;
- for the T03 → T07 pair only, the minute-mean line-of-sight (LOS) wind speed of two beams of the nacelle LiDAR
  on T07, which looks upwind towards T03's wake.

Any method is welcome: an engineering wake model, CFD, machine learning, a lookup table, or a mix. You may use
anything in the public datapack to build and tune it. You may also use the examples below (the copy of the
upstream turbine and the FLORIS example) inside your own submission, as a feature or blended with your model, say.

| Pair | Upstream turbine is at | Spacing | Scoring periods (UTC, end exclusive) | Minutes |
|---|---|---|---|---|
| T03 → T07 | 209° from T07 | 389 m, 4.7 D | 2026-09-01 02:00 – 04:30 | 150 |
| | | | 2026-09-04 03:00 – 07:00 | 240 |
| | | | 2026-10-04 00:00 – 04:00 | 240 |
| | | | 2026-11-14 13:00 – 19:30 | 390 |
| T11 → T14 | 238° from T14 | 404 m, 4.9 D | 2026-06-11 02:00 – 06:30 | 270 |
| | | | 2026-07-30 23:30 – 2026-07-31 07:00 | 450 |
| | | | 2026-10-16 04:30 – 08:30 | 240 |
| T07 → T08 | 276° from T08 | 501 m, 6.1 D | 2026-10-10 20:00 – 2026-10-11 00:00 | 240 |
| T07 → T04 | 327° from T04 | 419 m, 5.1 D | 2026-07-18 21:00 – 2026-07-19 00:00 | 180 |
| | | | 2026-08-20 15:30 – 2026-08-21 00:00 | 510 |

"209° from T07" means T03 is on a bearing of 209° from T07, so T07 sits in the centre of T03's
wake when the wind blows from 209°. These bearings are from the turbine positions only; the direction signals
can sit a few degrees away from them (see [Things to know about the data](#things-to-know-about-the-data)). D is
the rotor diameter. That is 2,910 minutes in all, 1,020 of them in the
T03 → T07 pair.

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

These instructions are for version 0.5.4 or later: earlier versions have an older scoring period for T11 → T14
or write submissions without the `row_id` column Kaggle needs.

[The simplest submission](#the-simplest-submission-copy-the-upstream-turbine) below is a complete example that
needs nothing else.

## The data

### Training data: the public datapack

[Hill of Towie open dataset v2.2.0](https://zenodo.org/records/25017004) on Zenodo. Its `README.md` and
`Hill_of_Towie_data_dictionary.md` describe every file and column; read the dictionary's sections on reference
frames and on the fastlog. The parts that matter here:

- `turbine_fastlog.zip`: about 1 Hz turbine data for 2026-01-01 to 2026-04-30. All 21 turbines have the five
  Dynamic Yaw (DY) controller tags; T01, T02, T03, T04, T05, T07, T11, T13 and T14 also have 15 turbine tags
  (power, wind speed, yaw position and so on). **T08 has no 1 Hz power in the datapack**; its power is in the
  10-minute SCADA.
- `lidar_data.zip`: the ZXTM nacelle LiDAR on T07 (unit 5060), 2025-12-12 to 2026-04-30, and a ZX300 ground LiDAR.
- `2016.zip` … `2026.zip`: 10-minute SCADA for every turbine, to 2026-04.
- `Hill_of_Towie_turbine_metadata.csv`: turbine positions. Every turbine is a Siemens SWT-2.3-VS-82: 2,300 kW
  rated, 82 m rotor diameter, 59 m hub height. No manufacturer power or thrust curve is published; the worked
  example uses a generic one (`floris_inputs/swt_2_3_82_generic.yaml`).

The loaders in this repository download what they need from Zenodo on first use (several GB for the fastlog).

In the datapack period the DY controller was being validated with a toggle: the tag
`computed_driver_post_processed_toggle_state` is 1 when the controller is in charge (steering allowed) and 0 when
it is not, switching back and forth through the day. Toggle-off and toggle-on minutes in similar wind are the
cleanest view of what steering does. In the datapack period T03 and T11 steer. **T07 never steers in the datapack
period** (its commanded steering offset is always zero), so for the two T07 pairs the public data shows the
unsteered wake only.

### Scoring-day inputs

The scoring-day inputs are the `scoring_day_inputs` folder on the
[challenge's Kaggle page](https://www.kaggle.com/competitions/hill-of-towie-wind-turbine-wake-model-challenge/data).
You only need them for tags or averaging that the [pre-built minute tables](#pre-built-minute-tables) on the same
page do not hold.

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
- **The other three DY tags are not included, and the control in the scoring periods is not stated.** The
  toggle, the wake steering offset and the yaw target are left out: the wake does not feel a command, only where
  the nacelle points. Wake steering by the upstream turbine may or may not be on, and if it is on it may be
  calibrated differently from the open data. The downstream turbine does not steer in its pair's scoring periods.

The second folder, `lidar_data/timeseries/<unit>/`, is in the layout of the datapack's `lidar_data` and holds
LiDAR data that describes the inflow, for two of the upstream turbines. It is there to use as an input if you
want it. The files are whole UTC days: every day that a period, or the hour either side of it, falls on.

- **The ZXTM on T07 (unit 5060) for the T07 → T08 and T07 → T04 periods**, high-resolution and 10-minute files.
  T07 is the upstream turbine in these periods, so the ZXTM looks at the wind arriving at T07, and it gives a wind
  speed that does not depend on T07's nacelle anemometer. T07's yaw direction is in the fastlog for these days, so
  you know where the ZXTM points. The ZXTM turns with the nacelle, so its left-right difference changes with
  T07's yaw misalignment as well as with the wind: compare its range in the scoring periods with the training
  data before you rely on it.
  `load_zx_lidar_10min_data` with `lidar_unit_id="5060"` reads the ZXTM's 10-minute files, which are not in the
  [pre-built tables](#pre-built-minute-tables). Their `Wind Yaw Misalignment` columns (for example
  `FD Wind Yaw Misalignment (deg) at 208m`) have the opposite sign to the [yaw misalignment](#tags-that-matter) used
  here. In the training data T07 hardly misaligns, so the two only track each other once T07 is clearly off the wind.
  Each row is indexed by the start of its 10 minutes. Use `remove_bad_values=True` (0.5.3 or later): values from 9987
  to 9999 are ZX's sentinels for bad data (the datapack's data dictionary lists them), and the loaders empty them.
  In the ZXTM's 10-minute files the PDAC columns hold 9988 and 9989, and other columns 9991 and 9999.
  These files are the ZXTM's own 10-minute averages. The [ZXTM minute means](#pre-built-minute-tables) are built
  by the package from its high-resolution files, and are what the T03 → T07 LOS columns are scored on.
- **The ZX300 ground LiDAR (unit 2428) for the T11 → T14 periods**, 10-minute files. It stands about 280 m north
  of T11 and measures wind speed and direction at eleven heights from 17 m to 263 m, so it gives shear and veer.
  The 58 m columns are at hub height. Each row is indexed by the start of its 10 minutes. Besides the numeric
  columns, `load_zx_lidar_10min_data` returns four text columns (`Time and Date`, `Info. Flags`, `Status Flags`,
  `GPS`) that the pre-built table leaves out.

There is no ZXTM data for the T03 → T07 periods, where it is what you predict, and no LiDAR data for T03.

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

You get no data from the downstream turbine or from any other turbine for the scoring days. The 10-minute SCADA
in the datapack also ends before them.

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
exactly the minute values you will compute for the scoring days. Some turbine-days in the datapack have no turbine
tags (T11 on 2026-03-01, for one): a day like that raises an error unless you pass `allow_missing_days=True`, which
leaves the turbine's values empty there. `training_truth` and `training_truth_10min` always do that.

**Budget time for the first load.** Loading January to April for one pair can take tens of minutes, depending on
the machine and the disk; a second run comes from the cache. For T03 → T07, `training_truth` also reads the ZXTM,
which adds a few minutes. Nothing is printed while it runs unless you turn on logging, which gives a line per
week:

```python
import logging

logging.basicConfig(level=logging.INFO)
```

- **Load only the days you need.** A pair's scored wind direction window is rare for some pairs. To find the days
  worth loading, load the upstream turbine's consensus wind direction alone, which takes about a second per
  turbine-day: `load_hot_fl_data(data_dir=..., wtg_numbers=[3], start_dt=..., end_dt_excl=..., tags=[WD_COL])` with
  `WD_COL` from `minute_data` and `data_dir` the datapack's `Filestore` folder (`hot_open.settings.get_filestore_dir()`). Do not pick days from the 10-minute SCADA nacelle position (`wtc_NacelPos_mean`): it is in the
  turbine's own north frame, which for some turbines is far from true north.
- **How much there is.** In January to April there are roughly 5,000 minutes that pass the scored-minute filter
  for T03 → T07, 10,000 for T11 → T14 and under 2,000 for T07 → T04, which has little wind from its window in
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
`upstream_yaw_misalignment_deg`, …), the names the scoring-day minute table and the truth use, so the features
you train on have the same columns as the ones you will compute for the scoring days. The free-stream columns
`ws_raw`, `wd` and `ti` are the same in both. `pair_minute_df` also adds `upstream_scored`, as in the scoring-day
table: whether the minute passes the upstream turbine's part of the scored-minute filter (direction in the
pair's window, nacelle wind speed in [6, 12) m/s, normal operation and power above 150 kW). A training table also
has the downstream turbine's columns and, if you asked for the toggle tag, the toggle columns; the scoring-day
table has neither, so leave them out of your features.

Three things about the minute values that are easy to miss:

- `ti` is the standard deviation over the mean of the 1 Hz nacelle wind speed in a 10-minute window centred on the
  minute. It is not clipped, so it can be very low in steady wind and high in gusty or low wind; the FLORIS
  example clips it to 0.03 to 0.30 before giving it to the model.
- A turbine's yaw misalignment and yaw position are empty for a minute unless every second of it has a value,
  and `ti` is empty where more than a tenth of its window is missing. A few scoring-day minutes have gaps like
  this, and you still have to predict them.
- Of the `extra_tags`, only the toggle tag makes columns. Any other tag is loaded but does not appear in the
  minute table; read it with `load_hot_fl_data` if you want it.

You can also read the tag files yourself. Each is a parquet file with one value
column named after the tag and a time index in UTC without a time zone. The index is called `TimeStamp` in the
`Wtc_TDI_*` files and `timestamp` in the `computed_*` files. The files are not at 1 Hz: a tag is logged when it
changes, so power has several samples a second and a status tag may have one a day. If you build minute values
this way, check them against `make_minute_df` on a day or two, so that your training features match the ones
you will compute for the scoring days.

### Pre-built minute tables

The challenge's Kaggle page has the minute tables already built, so you can start modelling without loading any
1 Hz data. They hold exactly the values the functions above return, with a `pair` column added, and are written by
[`make_kaggle_data.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/make_kaggle_data.py).
Every table is a parquet file indexed by `timestamp_utc`, the start of the minute (or of the 10 minutes) in UTC:
it is the index, not a column, so call `reset_index()` if you want it as one. The files need only
pandas and pyarrow to read; the package is needed for the scoring functions. The examples read them with the
package's `read_parquet`, which is `pandas.read_parquet` made safe on Python 3.13, where reading a local file
the plain way can hang as the interpreter exits.

| File | Content |
|---|---|
| `train_T03_T07.parquet`, `train_T11_T14.parquet`, `train_T07_T04.parquet` | One row per minute of 2026-01-01 to 2026-04-30 for the pair: `minute_df_for_period` for both turbines with the toggle tag, renamed by `pair_minute_df`. The T03 → T07 table also has the two measured LOS columns to predict, `zxtm_126m_left_los_ms` and `zxtm_126m_right_los_ms`. |
| `train_T07_T08.parquet` | The same with T07's columns only, because T08 has no 1 Hz data in the datapack. |
| `train_T07_T08_10min.parquet` | `training_truth_10min` for T07 → T08: T08's 10-minute SCADA power beside 10-minute means of T07's values, with 10-minute means of `ti` and `upstream_yaw_misalignment_deg` added. `upstream_scored_minutes` counts the minutes of the block that pass T07's part of the scored-minute filter. |
| `train_zxtm_minute_means.parquet` | The ZXTM minute means at every range, height and side, in columns named `<range>\|<height>\|<side>`: the two to predict are `126.0\|59.0\|Left` and `126.0\|59.0\|Right`. `zxtm.read_zxtm_minute_means` reads it with (range, height, side) tuple columns, as `load_zxtm_minute_df` gives them; `read_parquet` keeps the flat names. |
| `test.parquet` | `scoring_minute_df` with `lead` and `trail` of an hour: the upstream turbine's minute values for every scoring period and the hour either side, 4,110 rows. The 2,910 rows with `in_period` are the submission's rows, in the template's order. |
| `train_zx300_10min.parquet` | The ZX300 ground LiDAR's 10-minute rows for 2026-01-01 to 2026-04-30: wind speed and direction at each height and its met station, numeric columns only, bad values empty. Indexed by the start of the 10 minutes; a block the ZX300 did not measure has no row. A minute belongs to the block that starts at the minute floored to 10 minutes. |
| `test_zxtm_minute_means.parquet` | The ZXTM minute means, in the training file's format, for the T07 → T08 and T07 → T04 periods and the hour either side. T07 is the upstream turbine there, so they describe its inflow. |
| `test_zx300_10min.parquet` | The ZX300 rows, in the training file's format, for the T11 → T14 periods and the hour either side. |
| `sample_submission.csv` | A valid submission: [the copy of the upstream turbine](#the-simplest-submission-copy-the-upstream-turbine). |

The training tables have the downstream turbine's columns (`downstream_power_kW` is the value to predict) and the
toggle columns; `test.parquet` has neither. To score a model on a training table as the challenge is scored, build
the truth from the table, which reads no other data:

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

And to write a submission from `test.parquet`:

```python
from pathlib import Path

from hot_open.parquet_io import read_parquet
from hot_open.wake_model_challenge.scoring import submission_template, write_submission

test = read_parquet("test.parquet")
minutes = test[test["in_period"]]  # same rows, in the same order, as the template
submission = submission_template()
submission["downstream_power_kW"] = ...  # your model, from minutes (and test, for lagged inputs)
# the T03 -> T07 rows also need both LOS speeds, finite and not negative, or the file is refused
submission["zxtm_126m_left_los_ms"] = ...
submission["zxtm_126m_right_los_ms"] = ...
write_submission(submission, Path("submission.csv"))
```

A training table is one unbroken run of minutes, while `test.parquet` stacks the ten periods, each with its hour
either side, so lagged and rolling inputs need a group in the test table and none in a training table:

```python
train["upstream_power_10min_kW"] = train["upstream_power_kW"].rolling(10, center=True, min_periods=5).mean()
test["upstream_power_10min_kW"] = (
    test.groupby("period_start")["upstream_power_kW"]
    .rolling(10, center=True, min_periods=5).mean()
    .droplevel("period_start")
)
```

The timestamps are stored at microsecond resolution. With pandas 2 the package's own tables are at nanosecond
resolution: the instants are the same and the tables align, but a strict comparison of the two (`Series.equals`,
`assert_frame_equal`, or comparing `asi8` values) reports a difference. With pandas 3 the challenge's minute
tables are at microsecond resolution too, but the LiDAR loaders (`load_zx_lidar_10min_data` and
`load_zxtm_minute_df`) still give nanoseconds: use `as_unit("us")` before comparing or intersecting their index
with a pre-built table's. `uv add hot-open` in a new project gives pandas 3, while the repository's own
environment, which the worked examples run in, has pandas 2.

The 1 Hz data is still there for anything the minute tables do not hold: other tags, other turbines, other
averaging.

### Tags that matter

| Tag | Meaning | In scoring inputs |
|---|---|---|
| `Wtc_TDI_ActPower_Value` | Active power, kW. | yes |
| `Wtc_TDI_AcWindSp_AcWindSp` | Nacelle anemometer wind speed, m/s. Behind the rotor, so not the free-stream speed. | yes |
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
| `computed_driver_post_processed_yaw_target_degrees` | Yaw target including steering. In the turbine's own north frame, not true north. | no |
| `computed_driver_post_processed_toggle_state` | 1 when the DY controller is in charge, 0 when it is not. | no |

**Yaw misalignment** here means yaw direction minus consensus wind direction, wrapped to ±180°. It is positive
when the rotor is turned clockwise (seen from above) from the wind. In the datapack the steering offset tag has
the opposite sign convention, so a commanded offset of +10° shows up as a misalignment of about −10°, and the yaw
direction lags the command and moves in steps. The measured misalignment is what the turbine actually did, and it
is all you have on scoring days. `hot_open.wake_model_challenge.minute_data.make_minute_df` computes a per-minute
misalignment this way.

FLORIS and PyWake both take yaw as positive counter-clockwise seen from above, the opposite of this misalignment,
so pass them the negative of it.

### The ZXTM LiDAR on T07

The ZXTM is a continuous-wave LiDAR on T07's nacelle. It scans a cone of 15° half-angle around T07's rotor axis
and turns with the nacelle, so where it looks depends on T07's yaw direction, which you do not have in the
T03 → T07 periods. T07's yaw direction will not be released for those periods, so you have to assume where the
ZXTM points.
T07 does not steer in the T03 → T07 periods, so it follows the wind with its normal yaw control; the example
assumes T07 faces T03's wind direction. Geometry, as confirmed by ZX Lidars and coded in
`hot_open.wake_model_challenge.zxtm`:

- The cone axis is horizontal (the instrument corrects for tilt and roll) and starts at the optical head, 3.2 m
  above hub height and 0.8 m behind the rotor plane.
- `Range (m)` is distance along the cone axis. At the 126 m range the scan circle has a radius of 33.8 m and is
  125.2 m in front of the rotor, which is 264 m (3.2 D) downwind of T03 when T07 faces it.
- Each row gives a `Left` and a `Right` LOS speed at five heights above ground ("rotor segment heights"). Left and
  right are as seen from the nacelle looking upwind. The values to predict are at **range 126 m, segment height
  59.0 m** (hub height): datapack columns `Left LOS Speed (m/s) at Rotor Segment Height 59.0m` and the `Right`
  equivalent, in rows with `Range (m)` equal to 126. The beams there are about 33 m either side of the axis.
  The scan circle at 126 m does not reach down to the lowest segment height, 26.2 m, so that column is empty at
  this range (78 minutes have a value in January to April). At the shorter ranges the circle is smaller, and
  these segment heights are empty in almost every minute: 26.2, 42.6 and 91.8 m at 48 m and 64 m; 26.2 and
  91.8 m at 85 m.
  (The data dictionary calls the range the distance "along the beam axis"; it means this cone axis.)
- When the wind direction is greater than the bearing to T03 (wind from further west), T03's wake passes T07 on
  the Left beam's side, so Left is the slower beam and L−R is negative; with the wind from the other side it is
  the Right beam. Plot the measured L−R against wind direction in the datapack to see where it changes sign.
- An LOS speed is the wind speed component along the beam, about 15° off the axis, and is reported as a
  magnitude: never negative.
- The ZXTM measures one range at a time, about 5 s at each of its six ranges in turn, so the 126 m range is
  measured for only about 10 s of each minute, in about two stays. Each high-resolution (`Wind_` file) row is a rolling
  mean of about 3 s of scans, so the rows of one stay are near copies of each other, and the first row of a stay
  is usually a bad value.
- The minute mean averages stays, not rows: each stay's value is the mean of its valid rows, it belongs to the
  minute holding its midpoint, and a minute with fewer than two valid stays is left empty
  (`hot_open.wake_model_challenge.zxtm.zxtm_minute_means`). Two short looks at a turbulent wake make a noisy
  minute mean, which is why the L−R term is scored on 10-minute blocks (see [How it is scored](#how-it-is-scored)).

## Working from the installed package

Everything a model needs that does not depend on the wake model is in the `hot-open` package
(`pip install hot-open`, Python 3.10 to 3.13), under `hot_open.wake_model_challenge`, so you do not need a clone of
this repository:

| Module | What it gives you |
|---|---|
| `scoring` | The pairs, periods and filter constants; `submission_template`, `write_submission`, `read_submission`; `score_training`, `score_training_by`, `score_training_10min`, `overall_score`. |
| `minute_data` | `scoring_minute_df`: one row per submission minute from the scoring-day inputs, with the free-stream inputs, the upstream turbine's power and yaw misalignment (in the same `upstream_…` columns whichever turbine is upstream), and whether the minute passes the upstream part of the scored-minute filter. `lead=` and `trail=` add up to an hour of minutes before and after each period. `upstream_minute_df` does the same for any one period, and `minute_df_for_period` builds the minute table for any turbines over a period of any length. |
| `layout` | `turbine_xy`: turbine positions in metres, true north up; `aligned_wind_direction_and_distance` for a pair. |
| `zxtm` | `probe_points`: where the ZXTM values are measured, for any wake model to sample, and `probe_points_for_yaws` for many yaw directions (one per minute, say) in one frame; `los_magnitude`; the measured minute means, with `write_zxtm_minute_means` and `read_zxtm_minute_means` to save and reload them. |
| `truth` | `training_truth`: the measured values for a pair and period in the datapack, for `score_training`. `training_truth_from_minutes`: the same from a minute table you have already loaded. `training_truth_10min`: the same at 10 minutes, for a downstream turbine with no 1 Hz power. |

```python
from pathlib import Path
from hot_open.wake_model_challenge.minute_data import scoring_minute_df

minutes = scoring_minute_df(fastlog_dirs=[Path("<scoring inputs>/turbine_fastlog/Filestore")])
```

Inputs for a minute may use the upstream turbine's data, and the LiDAR data where it is given, from before and
after that minute. `lead=` and `trail=`
add up to an hour of minutes before and after each period; the `in_period` column then marks the submission
minutes. The table stacks the ten periods one after another and `period_start` says which period a row belongs
to, so shift or roll within a period, or one period's rows take values from its neighbour:

```python
minutes = scoring_minute_df(fastlog_dirs=[...], lead=pd.Timedelta(minutes=5))
minutes["upstream_power_lag1_kW"] = minutes.groupby("period_start")["upstream_power_kW"].shift(1)
minutes = minutes[minutes["in_period"]]  # the template's rows
```

`hot_open` keeps its files in three folders, by default under `~/temp/hill-of-towie-open-source-analysis/`. Set
these environment variables, or put them in a `.env` file where you run from, to move them:

| Variable | What it holds |
|---|---|
| `HOT_OPEN_DATA_DIR` | The datapack. Files are downloaded from Zenodo into it when first needed. |
| `HOT_OPEN_CACHE_DIR` | Caches of loaded data; safe to delete. |
| `HOT_OPEN_OUTPUT_DIR` | Script outputs. |
| `HOT_OPEN_FILESTORE_DIR` | An existing datapack fastlog `Filestore` folder, if it is not under the data folder. |

The FLORIS worked example below is not in the package. It lives in this folder of the repository, together with
its FLORIS input files in [`floris_inputs/`](https://github.com/resgroup/hill-of-towie-open-source-analysis/tree/main/scripts/wake_model_challenge_2026/floris_inputs), and needs a clone to run.

## What to submit

One CSV with the same rows as [`submission_template.csv`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/src/hot_open/wake_model_challenge/submission_template.csv): one row per
minute of every period, 2,910 rows.

| Column | Content |
|---|---|
| `row_id` | The row's number, 0 to 2,909, as in the template. Do not change: Kaggle matches rows by it. |
| `timestamp_utc` | Start of the minute, as in the template (`2026-07-18T21:00:00Z`). Do not change. |
| `pair` | The turbine pair, as in the template. Do not change. |
| `downstream_power_kW` | Your prediction of the downstream turbine's mean power over that minute. |
| `zxtm_126m_left_los_ms` | T03 → T07 rows: the ZXTM Left LOS speed, range 126 m, height 59.0 m, minute mean. Predicted per minute, scored on 10-minute means. |
| `zxtm_126m_right_los_ms` | T03 → T07 rows: the same for the Right beam. |

A submission is rejected if a column is missing; a timestamp is missing, duplicated or extra; a `row_id` or `pair`
differs from the template's for its timestamp; a power is blank or not finite; or, in a T03 → T07 row, an LOS speed is blank, not finite or
negative. The two LOS columns are ignored in the other pairs' rows. Extra columns are ignored by the package's
scorer.

Submit the file on the
[challenge's Kaggle page](https://www.kaggle.com/competitions/hill-of-towie-wind-turbine-wake-model-challenge).
Kaggle wants the six columns and no empty cell, so put a number such as 0 in the LOS columns of the other
pairs' rows. To check a file before sending it:

```python
from pathlib import Path
from hot_open.wake_model_challenge.scoring import read_submission

read_submission(Path("submission.csv"))  # raises ValueError with the reason if it is not valid
```

To build one in Python, start from the blank template, fill in the value columns and write it:

```python
from pathlib import Path
from hot_open.wake_model_challenge.scoring import submission_template, write_submission

submission = submission_template()  # one row per minute, indexed by UTC time, with row_id and pair filled in
# fill submission["downstream_power_kW"] and, in T03 -> T07 rows, the two LOS columns
write_submission(submission, Path("submission.csv"))  # validates, then writes
```

The blank template CSV is also installed with the package, at `hot_open.wake_model_challenge.scoring.TEMPLATE_PATH`.

## How it is scored

The scorer is [`hot_open.wake_model_challenge.scoring`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/src/hot_open/wake_model_challenge/scoring.py); the measured values it compares against are not published.

You predict every minute, but only some are scored. A minute is scored for power when all of these hold:

- the upstream turbine's consensus wind direction (minute circular mean) is inside the pair's window:
  T03 → T07 [206°, 222°), T11 → T14 [228°, 256°), T07 → T08 [260°, 295°), T07 → T04 [312°, 342°);
- the upstream turbine's nacelle wind speed (minute mean) is in [6, 12) m/s;
- the upstream turbine's mean power is above 150 kW;
- both turbines operate normally for the whole minute: power above zero every second and not power limited.
  Power limited means `PowerRed_PowerRed` set, or `ActLimit_Power` below 2,300 kW. T11 regulates its power
  differently from the other turbines and its `ActLimit_Power` can follow its power, so for T11 it instead means
  `ActLimit_Power` less than 50 kW above its power. A missing `PowerRed_PowerRed` or `ActLimit_Power` value counts
  as not limited.

A T03 → T07 minute is scored for the LiDAR as well (LiDAR-scored) when it is scored for power and both measured
LOS values exist. So no minute is scored for anything unless both turbines operate normally. You can
work out the upstream turbine's part of this from your inputs. The downstream turbine's part and the LiDAR's
availability you cannot, so the set of scored minutes is not published.

- **Power error**, for each scored minute = (predicted downstream power − measured downstream power) / measured
  upstream power, capped at ±1.0. An error of 1.0 is the upstream turbine's whole output. In a few minutes the
  downstream turbine makes several times the upstream turbine's power, which no model can predict, and without
  the cap those minutes would decide the score.
- **L−R error**, for each 10-minute block (from :00, :10, …) with at least 5 LiDAR-scored minutes. Your L and R
  predictions are each averaged over the block's LiDAR-scored minutes, and so are the measured L and R. From each
  pair of means, **L−R** = 100 × (|L| − |R|) / ((|L| + |R|) / 2), the left-right difference in percent (LOS
  speeds are magnitudes, so |L| is just L); the L−R error is the difference between yours and the measured one,
  in percentage points. Only this asymmetry is scored, not the level of the LOS speeds: it is what moves when the
  wake moves sideways. It is scored on blocks rather than minutes because a measured LOS minute mean is only about
  two short looks at the wake (see
  [The ZXTM LiDAR on T07](#the-zxtm-lidar-on-t07)), so a minute's L−R is too noisy to score on its own. You still
  predict every minute, and only the block's LiDAR-scored minutes go into its means.

There are three power terms, one per upstream turbine (T03, T11, and T07 with its two pairs pooled), each the
root mean square of the power error over that turbine's scored minutes, and one L−R term, the root mean square of
the L−R error over the scored blocks:

```
score = 0.25 × (RMSE_T03 + RMSE_T11 + RMSE_T07) / 0.4  +  0.25 × RMSE_L−R / 20
```

Lower is better, and a perfect submission scores 0. The divisors 0.4 and 20 are round numbers chosen by hand, near
the errors of a simple empirical model without steering on toggle-on T03 → T07 minutes in the datapack: per
minute for power, per 10-minute block for L−R. They only put the four terms on a similar scale; a score of about 1
is a rough "no better than ignoring steering". The measurements are noisy and no model gets near 0.

On Kaggle the score is computed by
[`kaggle_metric.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/kaggle_metric.py),
which gives the same number as the package's scorer. Kaggle has a public and a private leaderboard: some whole
scoring periods count for the public one and the others for the private one, and each is the formula above on its
own periods. Which periods are public is not published.

## Scoring yourself on training data

You can score a model the same way on any period in the public datapack. `training_truth` builds the measured
values for a pair and period in the scorer's format, with the same minute averaging, direction smoothing and
normal-operation rules, and `score_training` returns the RMSE terms and how many minutes and L−R blocks were
scored:

```python
import pandas as pd
from hot_open.wake_model_challenge.scoring import PAIRS_BY_NAME, VALUE_COLS, score_training
from hot_open.wake_model_challenge.truth import training_truth

truth = training_truth(
    PAIRS_BY_NAME["T03->T07"],
    start_dt=pd.Timestamp("2026-02-20 00:00", tz="UTC"),
    end_dt_excl=pd.Timestamp("2026-02-20 04:20", tz="UTC"),
)
predictions = pd.DataFrame(index=truth.index, columns=list(VALUE_COLS), dtype=float)
# fill predictions["downstream_power_kW"] and, for T03 -> T07, the two LOS columns from your model
score_training(predictions, truth=truth)
```

It returns a dict keyed by upstream turbine: `power_rmse_T03` and `power_minutes_T03` for each pair scored, and
for T03 → T07 also `lr_rmse_pct_points`, `lidar_minutes` and `lidar_blocks`. `overall_score` (also in `scoring`)
turns terms into the challenge score. It needs all four (T03, T11 and T07 power, and L−R), so on training data
score each pair on its own and merge the dicts: `overall_score({**terms_t03, **terms_t11, **terms_t04})`, where
T07's term comes from T07 → T04 alone.

- It needs 1 Hz data from both turbines of the pair, so it works for T03 → T07, T11 → T14 and T07 → T04. T08
  has no 1 Hz power in the datapack. For T07 → T08, `training_truth_10min` gives T08's 10-minute SCADA power beside
  10-minute means of T07's wind direction, wind speed and power, and how many of the ten minutes pass T07's part
  of the scored-minute filter. Whether T08 operated normally is not known at that resolution, so the challenge's
  power term, which is per minute, cannot be computed for this pair. `score_training_10min` gives an approximate
  check instead: the same capped error on 10-minute means, over the blocks where at least 8 of the ten minutes pass
  T07's part of the filter and T08 makes power. Copying T07 scores 0.409 on it over January to April (545 blocks).
  T07 does not steer in the datapack period.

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
  error.
- The period can be months long.
- The truth has no toggle column. To score toggle-on and toggle-off minutes separately, load the minute table
  once with the toggle tag and build the truth from it with `training_truth_from_minutes`, which does not read the
  fastlog again (calling `training_truth` as well would, because the cache is keyed by the list of tags):

  ```python
  from hot_open.wake_model_challenge.scoring import score_training_by
  from hot_open.wake_model_challenge.truth import training_truth_from_minutes

  pair = PAIRS_BY_NAME["T03->T07"]
  minutes = pair_minute_df(minute_df_for_period(["T03", "T07"], free_stream_wtg="T03", ...,
                                                extra_tags=[TOGGLE_COL], allow_missing_days=True), pair=pair)
  truth = training_truth_from_minutes(pair, minute_df=minutes)
  toggle_on = minutes["upstream_toggle_on"]
  score_training(predictions[toggle_on], truth=truth[toggle_on])  # the toggle-on minutes alone
  score_training_by(predictions, truth=truth, by=toggle_on)  # {True: terms, False: terms}
  ```

  `score_training_by` (also in `scoring`) scores each group of minutes on its own and returns the terms per label.
  The labels can be anything with one value per row of the truth: a flag, the month, a wind speed bin. `False`
  above is every minute that is not toggle-on throughout, mixed minutes included; `upstream_toggle_off` marks the
  minutes that are toggle-off throughout.
- If you already have the ZXTM minute means from `zxtm.load_zxtm_minute_df`, pass them as `los_minutes=` and
  `training_truth_from_minutes` reads nothing at all. `training_truth_10min` likewise takes a minute table you
  have already loaded as `minute_df=`.
- It returns the terms only, not an overall score, because a training period does not have all four terms.
  `overall_score(terms)` gives the score formula above from terms that do hold all four, one power term per
  upstream turbine and the L−R term, and raises an error naming the missing one otherwise.
- For a power-only model, leave out the LOS columns (or leave them empty): only the power terms are scored.
- `training_truth` only builds truth for the datapack period.

## Things to know about the data

- **T11's power regulation** differs from the other turbines', which is why it has its own power-limit rule above.
  Minutes that rule marks as limited are not scored, but you still have to predict them.
- **Northing in general.** Tags ending `_true_degrees` have the controller's northing correction applied; turbine
  frame tags (`YawPos_Value`, `AcWindDr_Value`, the yaw target) do not. A correction can be a few degrees out and
  can change over time, and a few degrees matter at 5 D spacing.
- **Wake centre against bearing.** Where the data put the centre of a wake, in the upstream turbine's consensus
  direction, can be a few degrees from the bearing between the two turbines. Northing errors and the flow turning
  over the terrain both contribute, so check it in the datapack rather than trusting the geometry.
- **Control may differ from the datapack.** The upstream turbine's steering may or may not be on in a scoring
  period, and its calibration may differ from the open data, so a model that only reproduces the datapack's
  toggle-on behaviour may not carry over. A model of how the wake responds to where the upstream turbine's nacelle
  points should. T07 has no steered minutes in the datapack at all, so for the two T07 pairs that response has to
  come from T03 and T11, or from a wake model. Downstream turbines do not steer in their pairs' periods.
- **Nacelle anemometers can change.** A turbine's nacelle anemometer is not necessarily stable over time: its
  calibration or the transfer function applied to it can change. The relation between a turbine's nacelle wind
  speed and its power in the scoring periods may differ from the datapack's, so do not rely on it being the same.
  The scored-minute filter uses the nacelle wind speed as measured, whatever its calibration.
- **Season.** The datapack fastlog covers January to April; the scoring periods are July to November, and several
  are at night.

## The simplest submission: copy the upstream turbine

[`copy_upstream_submission.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/copy_upstream_submission.py) writes a valid submission with the installed package
alone, no clone and no wake model. It says the downstream turbine makes what the upstream turbine makes, and that
both ZXTM beams see the upstream turbine's nacelle wind speed. There is no wake in it, so it is a format check and
a floor to beat. All of it:

```python
from pathlib import Path

from hot_open.wake_model_challenge.minute_data import scoring_minute_df
from hot_open.wake_model_challenge.scoring import submission_template, write_submission

minutes = scoring_minute_df(fastlog_dirs=[Path("<scoring inputs>/turbine_fastlog/Filestore")])
submission = submission_template()  # same rows, in the same order, as minutes
submission["downstream_power_kW"] = minutes["upstream_power_kW"].fillna(0.0)
submission["zxtm_126m_left_los_ms"] = minutes["ws_raw"].fillna(0.0)
submission["zxtm_126m_right_los_ms"] = minutes["ws_raw"].fillna(0.0)
write_submission(submission, Path("submission.csv"))  # validates, then writes
```

A minute with no upstream data is never scored, so any finite value will do there. The first run takes a minute or
two to read the scoring-day inputs, depending on the machine and the disk.

## Worked example: FLORIS

[`example_submission.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/example_submission.py) writes a valid submission from the public
[FLORIS](https://github.com/NREL/floris) model in this folder. It is a starting point and a format check, not a
strong entry. Per minute it takes the free stream from the upstream turbine (nacelle wind speed times a fitted
factor `k`, consensus wind direction, and a turbulence intensity from the 1 Hz wind speed), gives the upstream
turbine its measured yaw misalignment and reads off the downstream turbine's power. For T03 → T07 it samples the
modelled flow at the two ZXTM beam positions, assuming T07 faces T03's wind direction. Wake parameters are FLORIS
defaults. A missing free-stream input is filled from the neighbouring minutes and a missing yaw misalignment is taken
as zero; the log says how many minutes of each it filled.

```commandline
uv sync --group wake-model-challenge
uv run python -m scripts.wake_model_challenge_2026.example_submission --fastlog-dir "<scoring inputs>/turbine_fastlog/Filestore"
```

It needs a clone of the repository: run it from the repository root. Add any other packages your own method needs
with `uv add`.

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
`--kaggle-dir <folder>` it reads the [pre-built minute tables](#pre-built-minute-tables) and takes 3 to 15
minutes, depending on the machine; without it, it loads the 1 Hz data first. Either way it needs the turbine
positions: if the datapack is not there it downloads the turbine metadata and the datapack's other small files
(11 files, 3 MB) from Zenodo into the data directory.

| Pair | Baseline | Power RMSE | Scored minutes | L−R RMSE | Scored blocks |
|---|---|---|---|---|---|
| T03 → T07 | copy upstream | 0.459 | 5,115 | 42.5 pp | 345 |
| T03 → T07 | FLORIS example | 0.464 | 5,115 | 22.3 pp | 345 |
| T11 → T14 | copy upstream | 0.411 | 10,469 | - | - |
| T11 → T14 | FLORIS example | 0.325 | 10,469 | - | - |
| T07 → T04 | copy upstream | 0.413 | 1,878 | - | - |
| T07 → T04 | FLORIS example | 0.311 | 1,878 | - | - |

These are the RMSE terms before they are divided by 0.4 and 20 (pp is percentage points). On T03 → T07 power the
FLORIS example scores slightly worse than copying the upstream turbine. It is better on the other two pairs and
on L−R, where the copy has no left-right difference at all.

For T07 → T08 the script prints a second table from `score_training_10min`, the approximate 10-minute check. The
FLORIS example is run on every minute of a block and averaged to 10 minutes:

| Pair | Baseline | 10-minute power RMSE | Scored blocks |
|---|---|---|---|
| T07 → T08 | copy upstream | 0.409 | 545 |
| T07 → T08 | FLORIS example | 0.215 | 545 |

This is not comparable with the per-minute RMSE of the other pairs: 10-minute means are smoother than minutes.

The other scripts show the model against measurements in the datapack period, on the night of 2026-02-20:

- [`hot_floris.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/hot_floris.py): the shared model, inputs and filters.
- [`toggle_off_t07.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/toggle_off_t07.py): fits `k` on T03 and predicts T07 power on toggle-off minutes.
- [`toggle_on_t07.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/toggle_on_t07.py): the same with T03's measured yaw on toggle-on minutes.
- [`zxtm_probes_t07.py`](https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/zxtm_probes_t07.py): modelled against measured ZXTM LOS speeds.
