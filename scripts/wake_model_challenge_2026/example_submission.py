"""Worked example: a Wakes in the Wild submission from the public FLORIS model.

For every scoring period it uses only the upstream turbine's fastlog, as a participant has:

- free stream per minute: ``k`` times the upstream turbine's nacelle wind speed, its DY consensus wind direction
  and a centred 10-minute TI from its 1 Hz wind speed
  (``hot_open.wake_model_challenge.minute_data.upstream_minute_df``);
- the upstream turbine gets its measured yaw misalignment and every other turbine zero yaw;
- ``k`` is fitted per upstream turbine for zero mean bias on its own power, over the minutes of its periods that
  pass the published scoring filter on the upstream turbine;
- the downstream power is FLORIS's power for the pair's downstream turbine;
- for T03 -> T07, the ZXTM LOS speeds are FLORIS sampled at the 126 m range, 59 m segment height Left and Right
  probes (``hot_open.wake_model_challenge.zxtm``). T07's yaw position is not known on scoring days, so the ZXTM is
  assumed to point into T03's wind direction.

Minutes with a missing input are filled from their neighbours (zero for a missing yaw misalignment), because a
submission needs a value for every minute.

Usage::

    python -m scripts.wake_model_challenge_2026.example_submission --fastlog-dir <Filestore dir> [--out <csv>]

``--fastlog-dir`` holds the scoring-day inputs as ``FL/HOT/<serial>/<date>/``; the default is the configured
Filestore.

Run with ``uv sync --group wake-model-challenge`` first.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
from floris import FlorisModel

from hot_open.settings import get_filestore_dir, get_out_dir
from hot_open.unpack import unpack_local_meta_data
from hot_open.wake_model_challenge.minute_data import (
    FREE_STREAM_COLS,
    UPSTREAM_SCORED_COL,
    UPSTREAM_YAW_MISALIGNMENT_COL,
    upstream_minute_df,
)
from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_POWER_COL,
    LEFT_LOS_COL,
    PAIRS,
    RIGHT_LOS_COL,
    UPSTREAM_POWER_COL,
    UPSTREAM_WTGS,
    TurbinePair,
    submission_template,
    write_submission,
)
from hot_open.wake_model_challenge.zxtm import HUB_HEIGHT_M, LOS_RANGE_M
from scripts.logger import setup_logger
from scripts.wake_model_challenge_2026.hot_floris import (
    fit_ws_scale,
    load_hot_floris_model,
    run_floris_minutes,
    yaw_angles_for,
)
from scripts.wake_model_challenge_2026.zxtm_probes import modelled_los_minutes

logger = logging.getLogger(__name__)


def period_minute_df(
    pair: TurbinePair, *, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, fastlog_dirs: list[Path]
) -> pd.DataFrame:
    """Return the FLORIS inputs for every minute of one scoring period, from the upstream turbine's fastlog only.

    ``fit_k`` marks the minutes that pass the scoring filter on the upstream turbine, before any gap is filled.
    """
    wtg = pair.upstream
    minute_df = upstream_minute_df(pair, start_dt=start_dt, end_dt_excl=end_dt_excl, fastlog_dirs=fastlog_dirs)
    minute_df["fit_k"] = (
        minute_df[UPSTREAM_SCORED_COL]
        & minute_df[FREE_STREAM_COLS].notna().all(axis=1)
        & minute_df[UPSTREAM_YAW_MISALIGNMENT_COL].notna()
    )
    n_filled = int(minute_df[FREE_STREAM_COLS].isna().any(axis=1).sum())
    n_no_yaw = int(minute_df[UPSTREAM_YAW_MISALIGNMENT_COL].isna().sum())
    if n_filled or n_no_yaw:
        logger.info(
            "%s %s: %d minutes with a filled free-stream input, %d with yaw misalignment set to zero",
            pair.name,
            start_dt,
            n_filled,
            n_no_yaw,
        )
    minute_df[FREE_STREAM_COLS] = minute_df[FREE_STREAM_COLS].ffill().bfill()
    minute_df[UPSTREAM_YAW_MISALIGNMENT_COL] = minute_df[UPSTREAM_YAW_MISALIGNMENT_COL].fillna(0.0)
    if minute_df[FREE_STREAM_COLS].isna().any(axis=None):
        msg = f"no usable {wtg} free-stream inputs from {start_dt} to {end_dt_excl}"
        raise ValueError(msg)
    return minute_df


def fit_k(*, minute_df: pd.DataFrame, wtg: str, fmodel: FlorisModel, turbine_names: list[str]) -> float:
    """Return the zero-bias wind speed scale for ``wtg``'s own power on the ``fit_k`` minutes of ``minute_df``."""
    fit_df = minute_df.loc[minute_df["fit_k"]]
    yaw = yaw_angles_for(
        df=fit_df, turbine_names=turbine_names, wtg=wtg, misalignment_col=UPSTREAM_YAW_MISALIGNMENT_COL
    )
    k = fit_ws_scale(
        modelled_power_fn=lambda k: run_floris_minutes(
            fmodel, turbine_names=turbine_names, df=fit_df, k=k, yaw_angles=yaw
        )[wtg].to_numpy(),
        measured_power=fit_df[UPSTREAM_POWER_COL],
    )
    logger.info("%s: fitted k=%.4f on %d minutes", wtg, k, len(fit_df))
    return k


def predict_pair(
    pair: TurbinePair, *, minute_df: pd.DataFrame, k: float, fmodel: FlorisModel, turbine_names: list[str]
) -> pd.DataFrame:
    """Return the value columns predicted for every minute of ``minute_df``, as from ``period_minute_df``.

    The LOS columns are empty unless the pair has the LiDAR.
    """
    yaw = yaw_angles_for(
        df=minute_df, turbine_names=turbine_names, wtg=pair.upstream, misalignment_col=UPSTREAM_YAW_MISALIGNMENT_COL
    )
    power = run_floris_minutes(fmodel, turbine_names=turbine_names, df=minute_df, k=k, yaw_angles=yaw)
    predictions = pd.DataFrame(index=minute_df.index, columns=[DOWNSTREAM_POWER_COL, LEFT_LOS_COL, RIGHT_LOS_COL])
    predictions = predictions.astype(float)
    predictions[DOWNSTREAM_POWER_COL] = power[pair.downstream].to_numpy()
    if pair.lidar:
        lidar_df = minute_df.assign(
            **{f"{pair.downstream}_yaw_position": minute_df["upstream_consensus_wind_direction_deg"]}
        )
        los = modelled_los_minutes(
            fmodel, turbine_names=turbine_names, df=lidar_df, k=k, yaw_angles=yaw, lidar_wtg=pair.downstream
        )
        predictions[LEFT_LOS_COL] = los[(LOS_RANGE_M, HUB_HEIGHT_M, "Left")].to_numpy()
        predictions[RIGHT_LOS_COL] = los[(LOS_RANGE_M, HUB_HEIGHT_M, "Right")].to_numpy()
    return predictions


def make_example_submission(*, fastlog_dirs: list[Path], metadata_df: pd.DataFrame) -> pd.DataFrame:
    """Return a submission, indexed and ordered like ``scoring.submission_template()``."""
    fmodel, turbine_names = load_hot_floris_model(metadata_df)
    submission = submission_template()
    for wtg in UPSTREAM_WTGS:
        pairs = [pair for pair in PAIRS if pair.upstream == wtg]
        minute_dfs = {
            (pair.name, start): period_minute_df(pair, start_dt=start, end_dt_excl=end_excl, fastlog_dirs=fastlog_dirs)
            for pair in pairs
            for start, end_excl in pair.periods
        }
        k = fit_k(minute_df=pd.concat(minute_dfs.values()), wtg=wtg, fmodel=fmodel, turbine_names=turbine_names)
        for pair in pairs:
            df = pd.concat([minute_df for (name, _), minute_df in minute_dfs.items() if name == pair.name])
            predictions = predict_pair(pair, minute_df=df, k=k, fmodel=fmodel, turbine_names=turbine_names)
            value_cols = list(predictions.columns) if pair.lidar else [DOWNSTREAM_POWER_COL]
            submission.loc[df.index, value_cols] = predictions[value_cols].to_numpy()
    return submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a FLORIS example submission for the wake steering challenge.")
    parser.add_argument("--fastlog-dir", type=Path, action="append", dest="fastlog_dirs")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out_dir = get_out_dir(dir_name=Path(__file__).stem)
    setup_logger(out_dir / f"{Path(__file__).stem}.log")
    submission = make_example_submission(
        fastlog_dirs=args.fastlog_dirs or [get_filestore_dir()], metadata_df=unpack_local_meta_data()
    )
    out_path = args.out or out_dir / "submission.csv"
    logger.info("Writing: %s", out_path)
    write_submission(submission, out_path)


if __name__ == "__main__":
    main()
