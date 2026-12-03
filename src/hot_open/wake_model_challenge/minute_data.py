"""Minute data for the Hill of Towie wake steering challenge, built as the scorer's truth is built.

``load_period_fl_df`` loads the 1 Hz fastlog of a period, ``make_minute_df`` aggregates it to one row per minute
and ``normal_minutes`` gives the normal-operation flag the scored minutes use. With these, the direction, speed,
power and flags of training minutes are computed the same way as those of the scoring periods.
``minute_df_for_period`` does all three for a period of any length, loading it in blocks of days.
``upstream_minute_df`` does so from the upstream turbine's data only, and ``scoring_minute_df`` for every
scoring period at once. ``pair_minute_df`` names a training table's columns as those two do and adds the same
``UPSTREAM_SCORED_COL``.

A turbine operates normally in a minute when it makes power every second and is never known to be power limited:
its power reduction flag ``PowerRed_PowerRed`` set, or ``ActLimit_Power`` below rated or, for the
``HEADROOM_NORMAL_WTGS``, less than ``MIN_ACT_LIMIT_HEADROOM_KW`` above its power.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from hot_open.circular_math import circ_mean_resample_degrees
from hot_open.fastlog_helpers import load_hot_fl_data
from hot_open.settings import get_filestore_dir
from hot_open.wake_model_challenge.scoring import (
    MIN_UPSTREAM_POWER_KW,
    PAIR_COL,
    PAIRS_BY_NAME,
    SCORING_PERIODS,
    TIMESTAMP_COL,
    UPSTREAM_NORMAL_COL,
    UPSTREAM_POWER_COL,
    WS_RANGE_MS,
    TurbinePair,
)

logger = logging.getLogger(__name__)

POWER_COL = "ActPower_Value"
WS_COL = "AcWindSp_AcWindSp"
GEN_STATE_COL = "GenState_GenState"
ACT_LIMIT_COL = "ActLimit_Power"
POWER_RED_COL = "PowerRed_PowerRed"
TOGGLE_COL = "computed_driver_post_processed_toggle_state"
WD_COL = "computed_core_post_processed_consensus_wind_direction_true_degrees"
YAW_POS_COL = "computed_driver_pre_processed_yaw_direction_true_degrees"

RATED_POWER_KW = 2300.0
SECONDS_PER_MINUTE = 60
SERIAL_OFFSET = 2304509
TI_WINDOW = pd.Timedelta(minutes=10)
TI_MIN_SAMPLE_FRACTION = 0.9
MAX_WD_GAP = pd.Timedelta(minutes=10)
MISALIGNMENT_WD_WINDOW = pd.Timedelta(minutes=5)
FREE_STREAM_COLS = ["ws_raw", "wd", "ti"]
HEADROOM_NORMAL_WTGS = frozenset({"T11"})
MIN_ACT_LIMIT_HEADROOM_KW = 50.0
POWER_FFILL_LIMIT_S = 5
UPSTREAM_SCORED_COL = "upstream_scored"
IN_PERIOD_COL = "in_period"
PERIOD_START_COL = "period_start"
FREE_STREAM_WTG_ATTR = "free_stream_wtg"
UPSTREAM_YAW_MISALIGNMENT_COL = "upstream_yaw_misalignment_deg"
UPSTREAM_YAW_POSITION_COL = "upstream_yaw_position_deg"
_ROLE_COLS = {
    "power": "power_kW",
    "normal": "normal",
    "yaw_misalignment": "yaw_misalignment_deg",
    "yaw_position": "yaw_position_deg",
    "toggle_on": "toggle_on",
    "toggle_off": "toggle_off",
    "toggle_mean": "toggle_mean",
}
_UPSTREAM_SCORED_INPUT_COLS = ("wd", "ws_raw", UPSTREAM_NORMAL_COL, UPSTREAM_POWER_COL)
NO_LEAD = pd.Timedelta(0)
MAX_LEAD = pd.Timedelta(hours=1)
MINUTE_TAGS = (POWER_COL, WS_COL, ACT_LIMIT_COL, POWER_RED_COL, WD_COL, YAW_POS_COL)
MAX_LOAD_DAYS = 7


def check_data_present(
    fl_df: pd.DataFrame, *, wtgs: Sequence[str], start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp
) -> None:
    """Raise ``ValueError`` if any of ``wtgs`` has no fastlog power on a day from ``start_dt`` to ``end_dt_excl``."""
    for wtg, day in days_without_power(fl_df, wtgs=wtgs, start_dt=start_dt, end_dt_excl=end_dt_excl):
        msg = f"no fastlog power data for {wtg} on {day.date()}"
        raise ValueError(msg)


def days_without_power(
    fl_df: pd.DataFrame, *, wtgs: Sequence[str], start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp
) -> list[tuple[str, pd.Timestamp]]:
    """Return each turbine of ``wtgs`` and day from ``start_dt`` to ``end_dt_excl`` with no fastlog power."""
    missing = []
    for wtg in wtgs:
        has_power = (wtg, POWER_COL) in fl_df.columns
        for day in pd.date_range(start_dt.floor("D"), end_dt_excl, freq="D", inclusive="left"):
            in_day = (fl_df.index >= day) & (fl_df.index < day + pd.Timedelta(days=1))
            if not has_power or fl_df.loc[in_day, (wtg, POWER_COL)].notna().sum() == 0:
                missing.append((wtg, day))
    return missing


def fill_short_direction_gaps(wd: pd.Series, *, max_gap: pd.Timedelta = MAX_WD_GAP) -> pd.Series:
    """Linearly interpolate interior NaN runs in a regular direction series (degrees) shorter than ``max_gap``.

    Interpolation is on the unwrapped angle, so a gap across north takes the short way round.
    """
    valid = wd.notna()
    unwrapped = pd.Series(np.nan, index=wd.index)
    unwrapped[valid] = np.rad2deg(np.unwrap(np.deg2rad(wd[valid].to_numpy())))
    filled = unwrapped.interpolate(method="time", limit_area="inside")

    run_id = valid.cumsum()
    run_length = (~valid).groupby(run_id).transform("sum")
    step = wd.index.to_series().diff().median()
    too_long = ~valid & (run_length * step >= max_gap)
    filled[too_long] = np.nan
    return filled % 360


def rolling_turbulence_intensity(ws_1hz: pd.Series, *, at: pd.DatetimeIndex) -> pd.Series:
    """Return TI at times ``at``: std / mean of the 1 Hz wind speed over a ``TI_WINDOW`` window centred on each time.

    Windows with fewer than ``TI_MIN_SAMPLE_FRACTION`` of their samples give NaN.
    """
    min_periods = int(TI_MIN_SAMPLE_FRACTION * TI_WINDOW.total_seconds())
    rolling = ws_1hz.rolling(TI_WINDOW, center=True, min_periods=min_periods)
    ti = rolling.std() / rolling.mean()
    return ti.reindex(at)


def rolling_circular_mean_degrees(wd_1hz: pd.Series, *, window: pd.Timedelta) -> pd.Series:
    """Return the circular mean of a 1 Hz direction series (degrees) over a ``window`` window centred on each time.

    Windows with fewer than ``TI_MIN_SAMPLE_FRACTION`` of their samples give NaN.
    """
    min_periods = int(TI_MIN_SAMPLE_FRACTION * window.total_seconds())
    radians = np.deg2rad(wd_1hz)
    sin_mean = np.sin(radians).rolling(window, center=True, min_periods=min_periods).mean()
    cos_mean = np.cos(radians).rolling(window, center=True, min_periods=min_periods).mean()
    return pd.Series(np.rad2deg(np.arctan2(sin_mean, cos_mean)) % 360, index=wd_1hz.index)


def yaw_misalignment(*, yaw_pos: pd.Series, wd: pd.Series) -> pd.Series:
    """Return ``yaw_pos - wd`` in degrees, wrapped to [-180, 180)."""
    return (yaw_pos - wd + 180) % 360 - 180


def make_minute_df(fl_df: pd.DataFrame, *, free_stream_wtg: str, wtgs: Sequence[str]) -> pd.DataFrame:
    """Aggregate the 1 Hz fastlog to one row per minute with free-stream inputs and per-turbine power and flags.

    The free-stream columns (``FREE_STREAM_COLS``) come from ``free_stream_wtg``: its nacelle wind speed, its
    consensus wind direction with gaps under ``MAX_WD_GAP`` interpolated, and a TI over a centred ``TI_WINDOW``.
    The per-turbine columns are made for each of ``wtgs``. ``{wtg}_normal`` is the scorer's normal-operation flag
    from ``normal_minutes``, so ``fl_df`` should have its status tags forward-filled, as from
    ``load_period_fl_df``.
    ``{wtg}_yaw_misalignment`` is the minute mean of the 1 Hz misalignment against the turbine's own consensus
    wind direction smoothed over a centred ``MISALIGNMENT_WD_WINDOW``, NaN unless every second is present.
    ``{wtg}_yaw_position`` is the circular minute mean of the yaw position, likewise NaN unless every second is
    present. The toggle columns are only made for turbines whose fastlog has the toggle tag. The yaw, direction
    and toggle tags are logged on change and forward-filled by ``load_hot_fl_data`` up to explicit NaNs and logger
    outages, so the per-second checks here catch those gaps, not unchanged values. The result's ``attrs`` record
    ``free_stream_wtg`` under ``FREE_STREAM_WTG_ATTR``.
    """
    one_min = pd.Timedelta(minutes=1)
    fs = pd.DataFrame(fl_df[free_stream_wtg])
    minute_df = pd.DataFrame(
        {
            "ws_raw": fs[WS_COL].resample(one_min).mean(),
            "wd": fill_short_direction_gaps(
                circ_mean_resample_degrees(fs[[WD_COL]], resample_timedelta=one_min)[WD_COL]
            ),
        }
    )
    minute_df.attrs[FREE_STREAM_WTG_ATTR] = free_stream_wtg
    minute_midpoints = pd.DatetimeIndex(minute_df.index) + one_min / 2
    ti = rolling_turbulence_intensity(fs[WS_COL], at=minute_midpoints)
    minute_df["ti"] = ti.to_numpy()
    for wtg in wtgs:
        d = pd.DataFrame(fl_df[wtg])
        smoothed_wd = rolling_circular_mean_degrees(d[WD_COL], window=MISALIGNMENT_WD_WINDOW)
        misalignment = yaw_misalignment(yaw_pos=d[YAW_POS_COL], wd=smoothed_wd).resample(one_min)
        minute_df[f"{wtg}_power"] = d[POWER_COL].resample(one_min).mean()
        minute_df[f"{wtg}_normal"] = normal_minutes(d, wtg=wtg)
        if TOGGLE_COL in d.columns:
            toggle = d[TOGGLE_COL].resample(one_min)
            full_toggle_minute = toggle.count() == SECONDS_PER_MINUTE
            minute_df[f"{wtg}_toggle_off"] = (toggle.max() == 0) & full_toggle_minute
            minute_df[f"{wtg}_toggle_on"] = (toggle.min() == 1) & full_toggle_minute
            minute_df[f"{wtg}_toggle_mean"] = toggle.mean()
        minute_df[f"{wtg}_yaw_misalignment"] = misalignment.mean().where(misalignment.count() == SECONDS_PER_MINUTE)
        yaw_pos = circ_mean_resample_degrees(d[[YAW_POS_COL]], resample_timedelta=one_min)[YAW_POS_COL]
        minute_df[f"{wtg}_yaw_position"] = yaw_pos.where(d[YAW_POS_COL].resample(one_min).count() == SECONDS_PER_MINUTE)
    return minute_df


def normal_minutes(wtg_fl_df: pd.DataFrame, *, wtg: str) -> pd.Series:
    """Return per minute whether the turbine made power every second and was never known to be power limited.

    ``wtg_fl_df`` is one turbine's 1 Hz fastlog with ``ActLimit_Power`` and ``PowerRed_PowerRed`` already
    forward-filled, as from ``load_period_fl_df``; a missing value of either counts as not limited.
    """
    act_limit, power = wtg_fl_df[ACT_LIMIT_COL], wtg_fl_df[POWER_COL]
    limited = wtg_fl_df[POWER_RED_COL] > 0
    if wtg in HEADROOM_NORMAL_WTGS:
        limited |= act_limit - power < MIN_ACT_LIMIT_HEADROOM_KW
    else:
        limited |= act_limit < RATED_POWER_KW
    normal = (power > 0) & ~limited
    return normal.resample(pd.Timedelta(minutes=1)).sum() == SECONDS_PER_MINUTE


def _has_day(wtg: str, *, day: pd.Timestamp, fastlog_dir: Path) -> bool:
    return (fastlog_dir / "FL" / "HOT" / str(int(wtg[1:]) + SERIAL_OFFSET) / f"{day:%Y-%m-%d}").is_dir()


def fastlog_dir_for(wtg: str, *, day: pd.Timestamp, fastlog_dirs: Sequence[Path]) -> Path:
    """Return the first of ``fastlog_dirs`` holding ``FL/HOT/<serial>/<date>/`` for ``wtg`` on ``day``."""
    serial = int(wtg[1:]) + SERIAL_OFFSET
    for fastlog_dir in fastlog_dirs:
        if _has_day(wtg, day=day, fastlog_dir=fastlog_dir):
            return fastlog_dir
    msg = f"no fastlog for {wtg} ({serial}) on {day:%Y-%m-%d} in {list(fastlog_dirs)}"
    raise FileNotFoundError(msg)


def _lenient_fastlog_dir(wtg: str, *, days: pd.DatetimeIndex, fastlog_dirs: Sequence[Path]) -> Path:
    serial = int(wtg[1:]) + SERIAL_OFFSET
    for day in days:
        for fastlog_dir in fastlog_dirs:
            if (fastlog_dir / "FL" / "HOT" / str(serial) / f"{day:%Y-%m-%d}").is_dir():
                return fastlog_dir
    return fastlog_dirs[0]


def _on_one_second_grid(
    fl_df: pd.DataFrame, *, wtgs: Sequence[str], start: pd.Timestamp, end_excl: pd.Timestamp
) -> pd.DataFrame:
    index = pd.date_range(start, end_excl, freq="1s", inclusive="left", name="timestamp")
    if fl_df.empty:
        return pd.DataFrame(np.nan, index=index, columns=pd.MultiIndex.from_product([list(wtgs), list(MINUTE_TAGS)]))
    fl_df = fl_df.reindex(index=index)
    for wtg in wtgs:
        for tag in MINUTE_TAGS:
            if (wtg, tag) not in fl_df.columns:
                fl_df[(wtg, tag)] = np.nan
    return fl_df


def concat_turbines(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Return the turbines' 1 Hz frames side by side on the union of their time indexes.

    The index frequency is dropped first. pandas 2 forms the union of two regular microsecond indexes of different
    lengths wrongly (one row every 1,000 s), which would blank almost every second of a period in which one turbine
    stops logging before the other.
    """
    no_freq = [part.set_index(pd.DatetimeIndex(part.index, freq=None)) for part in parts]  # type: ignore[arg-type]
    return pd.concat(no_freq, axis=1)


def load_period_fl_df(  # noqa: PLR0913
    wtgs: Sequence[str],
    *,
    start: pd.Timestamp,
    end_excl: pd.Timestamp,
    fastlog_dirs: Sequence[Path] | None = None,
    extra_tags: Sequence[str] = (),
    allow_missing_days: bool = False,
) -> pd.DataFrame:
    """Return the 1 Hz fastlog of ``wtgs`` for one period, with the status tags and power forward-filled.

    It starts at the midnight before ``start``, where the loader has a value for the status tags that are logged
    on change, and runs ``TI_WINDOW`` past ``end_excl`` so the smoothing at the period edges sees data either side.
    A ``start`` within ``TI_WINDOW`` of midnight reaches into the previous day, if a turbine has a folder for it.
    ``ActLimit_Power`` and ``PowerRed_PowerRed`` are forward-filled without limit and power up to
    ``POWER_FFILL_LIMIT_S``. ``fastlog_dirs`` defaults to the configured filestore, and each turbine is read from
    the first of them that has its folder for the start day. Only the ``MINUTE_TAGS``, which are what
    ``make_minute_df`` needs, are loaded; ``extra_tags`` adds more. A turbine with no power on one of the days
    raises ``ValueError`` unless ``allow_missing_days``, which leaves all that turbine's values NaN on that day and
    reads the turbine from the first of ``fastlog_dirs`` that has its folder for any day of the period. A long
    period is held in memory at 1 Hz, so use ``minute_df_for_period`` for more than a few days.
    """
    if fastlog_dirs is None:
        fastlog_dirs = [get_filestore_dir()]
    load_start, load_end_excl = (start - TI_WINDOW).floor("D"), end_excl + TI_WINDOW
    days = pd.date_range(start.floor("D"), end_excl, freq="D", inclusive="left")
    parts = []
    for wtg in wtgs:
        data_dir = (
            _lenient_fastlog_dir(wtg, days=days, fastlog_dirs=fastlog_dirs)
            if allow_missing_days
            else fastlog_dir_for(wtg, day=start, fastlog_dirs=fastlog_dirs)
        )
        wtg_load_start = load_start if _has_day(wtg, day=load_start, fastlog_dir=data_dir) else start.floor("D")
        parts.append(
            load_hot_fl_data(
                data_dir=data_dir,
                wtg_numbers=[int(wtg[1:])],
                start_dt=wtg_load_start,
                end_dt_excl=load_end_excl,
                tags=[*MINUTE_TAGS, *extra_tags],
            )
        )
    fl_df = concat_turbines(parts)
    if allow_missing_days:
        fl_df = _on_one_second_grid(fl_df, wtgs=wtgs, start=load_start, end_excl=load_end_excl)
    missing = days_without_power(fl_df, wtgs=wtgs, start_dt=start, end_dt_excl=end_excl)
    if missing and not allow_missing_days:
        wtg, day = missing[0]
        msg = f"no fastlog power data for {wtg} on {day.date()}"
        raise ValueError(msg)
    for wtg in wtgs:
        for col in (ACT_LIMIT_COL, POWER_RED_COL):
            fl_df[(wtg, col)] = fl_df[(wtg, col)].ffill()
        fl_df[(wtg, POWER_COL)] = fl_df[(wtg, POWER_COL)].ffill(limit=POWER_FFILL_LIMIT_S)
    for wtg, day in missing:
        logger.warning("no fastlog power data for %s on %s; its values are left empty", wtg, day.date())
        in_day = (fl_df.index >= day) & (fl_df.index < day + pd.Timedelta(days=1))
        fl_df.loc[in_day, fl_df.columns.get_level_values(0) == wtg] = np.nan
    return fl_df


def day_blocks(
    start: pd.Timestamp, end_excl: pd.Timestamp, *, max_days: int = MAX_LOAD_DAYS
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split ``start`` to ``end_excl`` into consecutive blocks of at most ``max_days`` days, cut at midnights."""
    if max_days < 1:
        msg = f"max_days must be at least 1, got {max_days}"
        raise ValueError(msg)
    edges = [start]
    while (next_edge := (edges[-1] + pd.Timedelta(days=max_days)).floor("D")) < end_excl:
        edges.append(next_edge)
    return list(zip(edges, [*edges[1:], end_excl], strict=True))


def minute_df_for_period(  # noqa: PLR0913
    wtgs: Sequence[str],
    *,
    free_stream_wtg: str,
    start: pd.Timestamp,
    end_excl: pd.Timestamp,
    fastlog_dirs: Sequence[Path] | None = None,
    extra_tags: Sequence[str] = (),
    allow_missing_days: bool = False,
) -> pd.DataFrame:
    """Return ``make_minute_df`` for ``wtgs``, one row per minute from ``start`` to ``end_excl``.

    The fastlog is loaded with ``load_period_fl_df`` in blocks of ``MAX_LOAD_DAYS`` days, so a period of months
    fits in memory and gives the same rows as a short one. ``fastlog_dirs`` defaults to the configured filestore.
    The toggle columns need the toggle tag in ``extra_tags``; any other extra tag is loaded but makes no column.
    The toggle-on and toggle-off flags are always boolean, so they can select rows: they are False where the
    toggle is not known, as in a block in which a turbine has no toggle data at all.
    A turbine with no power on one of the days raises ``ValueError`` unless ``allow_missing_days``, which leaves
    that turbine's values NaN there. Progress is logged at INFO level, one line per block.
    """
    parts = []
    blocks = day_blocks(start, end_excl)
    for i, (block_start, block_end_excl) in enumerate(blocks, start=1):
        logger.info("minute data for %s: block %d of %d, from %s", ", ".join(wtgs), i, len(blocks), block_start)
        fl_df = load_period_fl_df(
            wtgs,
            start=block_start,
            end_excl=block_end_excl,
            fastlog_dirs=fastlog_dirs,
            extra_tags=extra_tags,
            allow_missing_days=allow_missing_days,
        )
        block = make_minute_df(fl_df, free_stream_wtg=free_stream_wtg, wtgs=wtgs)
        parts.append(block.loc[(block.index >= block_start) & (block.index < block_end_excl)])
    index = pd.date_range(start, end_excl, freq="1min", inclusive="left", name=TIMESTAMP_COL)
    minute_df = pd.concat(parts).reindex(index)
    for col in minute_df.columns:
        if col.endswith(("_toggle_on", "_toggle_off")):
            minute_df[col] = minute_df[col].astype("boolean").fillna(value=False).astype(bool)
    minute_df.attrs[FREE_STREAM_WTG_ATTR] = free_stream_wtg
    return minute_df


def pair_minute_df(minute_df: pd.DataFrame, pair: TurbinePair) -> pd.DataFrame:
    """Return ``minute_df`` with ``pair``'s per-turbine columns named by role instead of turbine.

    ``{wtg}_<name>`` from ``make_minute_df`` becomes ``upstream_<name>`` or ``downstream_<name>``, with a unit
    suffix as in the scorer's truth: e.g. ``T03_power`` becomes ``UPSTREAM_POWER_COL`` (``upstream_power_kW``) and
    ``T07_power`` ``DOWNSTREAM_POWER_COL``. Other turbines' and shared columns are kept as they are. Training
    tables renamed this way have the same columns as ``upstream_minute_df`` and ``scoring_minute_df``.

    ``UPSTREAM_SCORED_COL`` is added from ``upstream_scored_minutes``, as in those two tables: whether the minute
    passes the upstream turbine's part of the scored-minute filter. That filter uses the free-stream ``wd`` and
    ``ws_raw``, so the column is only added when they come from the pair's upstream turbine: it is left out of a
    table built with another ``free_stream_wtg`` (read from ``FREE_STREAM_WTG_ATTR`` in ``minute_df.attrs``; a
    table that has lost its ``attrs`` is taken to have the upstream turbine as free stream) and of a table
    without the upstream turbine's columns.
    """
    renames = {}
    for role, wtg in (("upstream", pair.upstream), ("downstream", pair.downstream)):
        for name, new in _ROLE_COLS.items():
            renames[f"{wtg}_{name}"] = f"{role}_{new}"
    renamed = minute_df.rename(columns=renames)
    upstream_is_free_stream = minute_df.attrs.get(FREE_STREAM_WTG_ATTR, pair.upstream) == pair.upstream
    if upstream_is_free_stream and set(_UPSTREAM_SCORED_INPUT_COLS) <= set(renamed.columns):
        renamed[UPSTREAM_SCORED_COL] = upstream_scored_minutes(renamed, pair)
    return renamed


def upstream_scored_minutes(minute_df: pd.DataFrame, pair: TurbinePair) -> pd.Series:
    """Return per minute whether it passes the upstream turbine's part of ``pair``'s scored-minute filter.

    That is: direction in the pair's window, wind speed in ``WS_RANGE_MS``, normal operation and power above
    ``MIN_UPSTREAM_POWER_KW``. ``minute_df`` has ``wd`` and ``ws_raw`` from the upstream turbine and its
    ``UPSTREAM_NORMAL_COL`` and ``UPSTREAM_POWER_COL``, as named by ``pair_minute_df``. A minute with a missing
    value does not pass.
    """
    return (
        minute_df["wd"].between(*pair.wd_range_deg, inclusive="left")
        & minute_df["ws_raw"].between(*WS_RANGE_MS, inclusive="left")
        & minute_df[UPSTREAM_NORMAL_COL].astype("boolean").fillna(value=False).astype(bool)
        & minute_df[UPSTREAM_POWER_COL].gt(MIN_UPSTREAM_POWER_KW)
    )


def upstream_minute_df(
    pair: TurbinePair,
    *,
    start: pd.Timestamp,
    end_excl: pd.Timestamp,
    fastlog_dirs: Sequence[Path] | None = None,
    allow_missing_days: bool = False,
) -> pd.DataFrame:
    """Return one row per minute from ``start`` to ``end_excl`` built from ``pair``'s upstream turbine alone.

    The columns are those of ``make_minute_df`` with the upstream turbine as the free stream and its columns named
    as by ``pair_minute_df`` (``UPSTREAM_POWER_COL``, ``UPSTREAM_NORMAL_COL``, ``UPSTREAM_YAW_MISALIGNMENT_COL``,
    ``UPSTREAM_YAW_POSITION_COL``), plus the pair name and ``UPSTREAM_SCORED_COL``: whether the minute passes the
    upstream turbine's part of the scored-minute filter (direction in the pair's window, wind speed in
    ``WS_RANGE_MS``, normal operation and power above ``MIN_UPSTREAM_POWER_KW``). Gaps are left as NaN.
    ``fastlog_dirs`` and ``allow_missing_days`` are as for ``minute_df_for_period``.
    """
    wtg = pair.upstream
    minute_df = minute_df_for_period(
        [wtg],
        free_stream_wtg=wtg,
        start=start,
        end_excl=end_excl,
        fastlog_dirs=fastlog_dirs,
        allow_missing_days=allow_missing_days,
    )
    minute_df = pair_minute_df(minute_df, pair)
    minute_df[UPSTREAM_SCORED_COL] = upstream_scored_minutes(minute_df, pair)
    minute_df[PAIR_COL] = pair.name
    return minute_df


def scoring_minute_df(*, fastlog_dirs: Sequence[Path], lead: pd.Timedelta = NO_LEAD) -> pd.DataFrame:
    """Return ``upstream_minute_df`` for every scoring period, one row per submission minute in template order.

    ``fastlog_dirs`` holds the scoring-day inputs. Every row has the upstream turbine's values in the same columns,
    whichever turbine that is; ``PAIR_COL`` says which pair and ``PERIOD_START_COL`` which scoring period, by its
    start. ``lead``, a ``pd.Timedelta`` of whole minutes up to ``MAX_LEAD``, adds that many minutes before each
    period, for inputs lagged by the travel time to the downstream turbine; ``IN_PERIOD_COL`` marks the submission
    minutes, and selecting them gives the template's rows. The periods are stacked one after another, so group by
    ``PERIOD_START_COL`` before shifting or rolling, or the first rows of a period take values from the one before.
    """
    if not NO_LEAD <= lead <= MAX_LEAD or lead % pd.Timedelta(minutes=1):
        msg = f"lead must be a whole number of minutes between 0 and {MAX_LEAD}, got {lead}"
        raise ValueError(msg)
    parts = []
    for start, end_excl, name in SCORING_PERIODS:
        part = upstream_minute_df(PAIRS_BY_NAME[name], start=start - lead, end_excl=end_excl, fastlog_dirs=fastlog_dirs)
        part[IN_PERIOD_COL] = part.index >= start
        part[PERIOD_START_COL] = start
        parts.append(part)
    return pd.concat(parts)
