"""Shared helpers for the public FLORIS model of HOT used by the Hill of Towie wake steering worked example.

The model is built from public information only: Zenodo turbine metadata, a generic PyWake turbine
(see ``make_turbine_yaml.py``) and FLORIS default wake parameters (``floris_inputs/hot_public.yaml``).

The minute data comes from ``hot_open.wake_model_challenge.minute_data``.

The functions here take any free-stream turbine. The defaults (``FREE_STREAM_WTG`` and the other constants) are
those of the datapack-period scripts ``toggle_off_t07.py``, ``toggle_on_t07.py`` and ``zxtm_probes_t07.py``, which
look at the T03 -> T07 pair on the night of 2026-02-20 (``WINDOW_START`` to ``WINDOW_END_EXCL``). There, per minute,
the free stream is ``k`` times T01's nacelle anemometer wind speed, T01's DY consensus wind direction (gaps under
10 minutes interpolated) and a centred 10-minute TI from T01's 1 Hz anemometer; T01 is used because it is upwind of
T03 in that sector. T03 gets its measured yaw misalignment (yaw position minus its own DY consensus wind direction,
smoothed over a centred 5 minutes) and every other turbine zero yaw. ``k`` is fitted so FLORIS has zero mean bias on
T03 power on toggle-off minutes, when T03 is unwaked; T07 power is then an out-of-sample prediction.
``example_submission.py`` instead takes the free stream from each pair's upstream turbine, because that is all a
participant has on scoring days.

Run with ``uv sync --group wake-model-challenge`` first.
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from floris import FlorisModel, TimeSeries
from scipy.optimize import brentq

from hot_open.settings import get_filestore_dir
from hot_open.wake_model_challenge.layout import local_east_north
from hot_open.wake_model_challenge.minute_data import (
    FREE_STREAM_COLS,
    RATED_POWER_KW,
    TOGGLE_COL,
    load_period_fl_df,
    make_minute_df,
)

logger = logging.getLogger(__name__)

FLORIS_INPUTS_DIR = Path(__file__).parent / "floris_inputs"
FARM_YAML_PATH = FLORIS_INPUTS_DIR / "hot_public.yaml"

FREE_STREAM_WTG = "T01"
CALIBRATION_WTG = "T03"
STEERING_WTG = "T03"
PREDICTION_WTG = "T07"
WTGS = [FREE_STREAM_WTG, CALIBRATION_WTG, PREDICTION_WTG]

# a night with steady flow down the T03 -> T07 line and the toggle switching
WINDOW_START = pd.Timestamp("2026-02-20 00:00", tz="UTC")
WINDOW_END_EXCL = pd.Timestamp("2026-02-20 04:20", tz="UTC")

STEERING_SECTOR_DEG = (192.0, 224.0)
WIND_SHEAR = 0.12
K_BOUNDS = (0.7, 1.3)
FLORIS_TI_RANGE = (0.03, 0.30)  # the measured TI is clipped to this before it goes to FLORIS
FLORIS_CHUNK_MINUTES = 2000  # FLORIS holds every minute of a run in memory at once, about 50 kB a minute here


def load_hot_floris_model(metadata_df: pd.DataFrame) -> tuple[FlorisModel, list[str]]:
    """Return the public FLORIS model with its layout set from ``metadata_df`` and its turbine names.

    ``metadata_df`` has ``Name``, ``Latitude`` and ``Longitude`` columns, as from ``unpack_local_meta_data``.
    """
    x, y = local_east_north(latitudes=metadata_df["Latitude"], longitudes=metadata_df["Longitude"])
    fmodel = FlorisModel(FARM_YAML_PATH)
    fmodel.set(layout_x=x, layout_y=y, wind_shear=WIND_SHEAR)
    return fmodel, metadata_df["Name"].tolist()


def run_floris(
    fmodel: FlorisModel,
    *,
    turbine_names: list[str],
    wind_speeds: npt.ArrayLike,
    wind_directions: npt.ArrayLike,
    turbulence_intensities: npt.ArrayLike,
    yaw_angles: npt.ArrayLike | None = None,
    index: pd.Index | None = None,
    chunk_size: int = FLORIS_CHUNK_MINUTES,
) -> pd.DataFrame:
    """Run FLORIS and return power in kW, one column per turbine.

    ``yaw_angles`` has shape ``(n_times, n_turbines)`` in the FLORIS convention (positive is a
    counter-clockwise rotor rotation seen from above); all zero if ``None``. FLORIS runs on ``chunk_size`` times
    at a time, so the memory it needs does not grow with the number of times; the powers are the same as from
    one run.
    """
    if chunk_size < 1:
        msg = f"chunk_size must be at least 1, got {chunk_size}"
        raise ValueError(msg)
    ws = np.asarray(wind_speeds, dtype=float)
    wd = np.asarray(wind_directions, dtype=float)
    ti = np.asarray(turbulence_intensities, dtype=float)
    yaw = np.zeros((len(ws), len(turbine_names))) if yaw_angles is None else np.asarray(yaw_angles, dtype=float)
    powers = [np.empty((0, len(turbine_names)))]
    for start in range(0, len(ws), chunk_size):
        chunk = slice(start, start + chunk_size)
        fmodel.set(
            wind_data=TimeSeries(wind_directions=wd[chunk], wind_speeds=ws[chunk], turbulence_intensities=ti[chunk]),
            yaw_angles=yaw[chunk],
        )
        fmodel.run()
        powers.append(fmodel.get_turbine_powers() / 1000)
    return pd.DataFrame(np.concatenate(powers), index=index, columns=turbine_names)


def yaw_angles_for(
    *, df: pd.DataFrame, turbine_names: list[str], wtg: str, misalignment_col: str | None = None
) -> npt.NDArray[np.float64]:
    """Return a FLORIS yaw array with ``wtg``'s measured misalignment and zero yaw on every other turbine.

    The misalignment is read from ``misalignment_col``, by default ``{wtg}_yaw_misalignment``. The measured
    misalignment (yaw position minus wind direction) is positive clockwise, so FLORIS gets its negative.
    """
    yaw = np.zeros((len(df), len(turbine_names)))
    yaw[:, turbine_names.index(wtg)] = -df[misalignment_col or f"{wtg}_yaw_misalignment"].to_numpy()
    return yaw


def run_floris_minutes(
    fmodel: FlorisModel,
    *,
    turbine_names: list[str],
    df: pd.DataFrame,
    k: float,
    yaw_angles: npt.ArrayLike | None = None,
    chunk_size: int = FLORIS_CHUNK_MINUTES,
) -> pd.DataFrame:
    """Run FLORIS on the free-stream columns of a minute DataFrame with wind speed scale ``k``.

    ``chunk_size`` is as for ``run_floris``.
    """
    return run_floris(
        fmodel,
        turbine_names=turbine_names,
        wind_speeds=k * df["upstream_nacelle_wind_speed_ms"].clip(lower=0),
        wind_directions=df["upstream_consensus_wind_direction_deg"],
        turbulence_intensities=df["upstream_nacelle_ti"].clip(*FLORIS_TI_RANGE),
        yaw_angles=yaw_angles,
        index=df.index,
        chunk_size=chunk_size,
    )


def fit_ws_scale(
    *,
    modelled_power_fn: Callable[[float], npt.NDArray[np.float64]],
    measured_power: npt.ArrayLike,
    bounds: tuple[float, float] = K_BOUNDS,
) -> float:
    """Return the wind speed scale ``k`` at which ``modelled_power_fn(k)`` has the same mean as ``measured_power``.

    Minutes with a missing value are left out: those where ``measured_power`` is not finite, or where
    ``modelled_power_fn`` is not finite at either bound, as FLORIS's power is for a minute with a missing input.
    ``ValueError`` is raised if that leaves no minute. If there is no such ``k`` within ``bounds``, the bound with
    the smaller bias is returned with a warning.
    """
    measured = np.asarray(measured_power, dtype=float)
    usable = np.isfinite(measured)
    for bound in bounds:
        usable = usable & np.isfinite(np.asarray(modelled_power_fn(bound), dtype=float))
    if not usable.any():
        msg = (
            f"cannot fit the wind speed scale: none of the {len(measured)} minutes has a finite measured power "
            "and a finite modelled power; check the inputs for missing values"
        )
        raise ValueError(msg)
    if not usable.all():
        logger.info(
            "fitting the wind speed scale on %d of %d minutes; the rest have a missing value",
            usable.sum(),
            len(measured),
        )
    measured_mean = float(np.mean(measured[usable]))

    def bias(k: float) -> float:
        return float(np.mean(np.asarray(modelled_power_fn(k), dtype=float)[usable])) - measured_mean

    bias_lo, bias_hi = bias(bounds[0]), bias(bounds[1])
    if np.sign(bias_lo) == np.sign(bias_hi):
        k = bounds[0] if abs(bias_lo) < abs(bias_hi) else bounds[1]
        logger.warning("no zero-bias k within %s; using the bound k=%.4f", bounds, k)
        return k
    return float(brentq(bias, *bounds, xtol=1e-5))


def fit_toggle_off_k(*, minute_df: pd.DataFrame, fmodel: FlorisModel, turbine_names: list[str]) -> float:
    """Return the zero-bias ``k`` for calibration turbine power on the toggle-off minutes of ``minute_df``.

    The steering turbine has its measured yaw misalignment.
    """
    off_df = filter_minutes(minute_df, toggle="off")
    yaw = yaw_angles_for(df=off_df, turbine_names=turbine_names, wtg=STEERING_WTG)
    k = fit_ws_scale(
        modelled_power_fn=lambda k: run_floris_minutes(
            fmodel, turbine_names=turbine_names, df=off_df, k=k, yaw_angles=yaw
        )[CALIBRATION_WTG].to_numpy(),
        measured_power=off_df[f"{CALIBRATION_WTG}_power"],
    )
    logger.info("fitted k=%.4f on %d toggle-off %s minutes", k, len(off_df), CALIBRATION_WTG)
    return k


def load_minute_df() -> pd.DataFrame:
    """Load the 1 Hz fastlog for ``WTGS`` and return the minute DataFrame for the ``WINDOW_START`` window."""
    fl_df = load_period_fl_df(
        WTGS,
        start_dt=WINDOW_START,
        end_dt_excl=WINDOW_END_EXCL,
        fastlog_dirs=[get_filestore_dir()],
        extra_tags=[TOGGLE_COL],
    )
    minute_df = make_minute_df(fl_df, free_stream_wtg=FREE_STREAM_WTG, wtgs=WTGS)
    return minute_df.loc[(minute_df.index >= WINDOW_START) & (minute_df.index < WINDOW_END_EXCL)]


def filter_minutes(minute_df: pd.DataFrame, *, toggle: Literal["off", "on"]) -> pd.DataFrame:
    """Keep in-sector minutes with all turbines operating normally, the DY toggle ``toggle`` all minute and the
    steering turbine's yaw misalignment present.
    """
    lo, hi = STEERING_SECTOR_DEG
    masks = {
        "free-stream inputs present": minute_df[FREE_STREAM_COLS].notna().all(axis=1),
        f"toggle {toggle} all minute": minute_df[[f"{wtg}_toggle_{toggle}" for wtg in WTGS]].all(axis=1),
        f"direction in {lo:g}-{hi:g} deg": minute_df["upstream_consensus_wind_direction_deg"].between(lo, hi),
        "all turbines normal": minute_df[[f"{wtg}_normal" for wtg in WTGS]].all(axis=1),
        f"{STEERING_WTG} yaw misalignment present": minute_df[f"{STEERING_WTG}_yaw_misalignment"].notna(),
    }
    keep = pd.Series(data=True, index=minute_df.index)
    removed = {}
    for name, mask in masks.items():
        removed[name] = int((keep & ~mask).sum())
        keep &= mask
    logger.info("toggle-%s minutes removed by each filter step: %s; %d kept", toggle, removed, keep.sum())
    if not keep.any():
        msg = f"no minutes survive the filter; removed by each step: {removed}"
        raise ValueError(msg)
    return minute_df.loc[keep]


def error_metrics(*, measured: pd.Series, modelled: pd.Series) -> dict[str, float | int]:
    err = modelled - measured
    return {"rmse_kw": float(np.sqrt((err**2).mean())), "bias_kw": float(err.mean()), "count": len(err)}


def shade_toggle_on(ax: plt.Axes, *, minute_df: pd.DataFrame) -> None:
    ax.fill_between(
        minute_df.index,
        0,
        1,
        where=minute_df[f"{STEERING_WTG}_toggle_mean"] > 0.5,
        step="post",
        transform=ax.get_xaxis_transform(),
        color="tab:green",
        alpha=0.15,
        label="toggle on",
    )


def plot_free_stream_inputs(
    *, ax_ws: plt.Axes, ax_ti: plt.Axes, ax_wd: plt.Axes, minute_df: pd.DataFrame, k: float
) -> None:
    """Plot the FLORIS free-stream wind speed, TI and wind direction, with the filter sector on the direction."""
    ax_ws.plot(
        minute_df.index,
        k * minute_df["upstream_nacelle_wind_speed_ms"],
        drawstyle="steps-post",
        label=f"{k:.3f} x {FREE_STREAM_WTG}",
    )
    ax_ws.set_ylabel("wind speed [m/s]")
    ax_ti.plot(
        minute_df.index, minute_df["upstream_nacelle_ti"], drawstyle="steps-post", label=f"{FREE_STREAM_WTG} anemometer"
    )
    ax_ti.set_ylabel("TI [-]")
    ax_wd.plot(
        minute_df.index,
        minute_df["upstream_consensus_wind_direction_deg"],
        drawstyle="steps-post",
        label=f"{FREE_STREAM_WTG} DY consensus",
    )
    for i, sector_edge in enumerate(STEERING_SECTOR_DEG):
        ax_wd.axhline(
            sector_edge, color="black", linestyle=":", linewidth=0.8, label="filter sector" if i == 0 else None
        )
    ax_wd.set_ylabel("wind direction [deg]")


def plot_scatter(*, measured: pd.Series, modelled: pd.Series, title: str, plot_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(measured, modelled, s=8, alpha=0.5)
    ax.plot([0, RATED_POWER_KW], [0, RATED_POWER_KW], color="black", linewidth=0.8)
    ax.set_xlabel("measured power [kW]")
    ax.set_ylabel("FLORIS power [kW]")
    ax.set_xlim(0, RATED_POWER_KW * 1.05)
    ax.set_ylim(0, RATED_POWER_KW * 1.05)
    ax.set_aspect("equal")
    ax.grid(visible=True, alpha=0.3)
    ax.set_title(title)
    logger.info("Writing: %s", plot_path)
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
