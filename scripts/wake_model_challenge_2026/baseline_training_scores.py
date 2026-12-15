"""Score the two README baselines on the public datapack with ``score_training``.

The baselines are the copy of the upstream turbine (``copy_upstream_submission.py``) and the method of the FLORIS
worked example (``example_submission.py``). Each is scored on January to April 2026 for the three pairs whose
downstream turbine has 1 Hz power in the datapack: T03 -> T07 (power and L-R), T11 -> T14 and T07 -> T04. Both are
scored on the same minutes, those the scorer picks from the truth, and the table has the counts of minutes and
L-R blocks beside each RMSE.

T07 -> T08 has no 1 Hz downstream power, so it gets a second table from ``score_training_10min``: the approximate
10-minute check, with the FLORIS example run on every minute of a block and averaged.

The FLORIS baseline is built as in the example, from the upstream turbine's minute values alone:

- ``k`` is fitted per upstream turbine for zero mean bias on its own power, over the minutes of the four months
  that pass the upstream turbine's part of the scored-minute filter and have every input;
- a missing TI is filled from its neighbours and a missing yaw misalignment is taken as zero;
- for T03 -> T07 the ZXTM is assumed to point into T03's wind direction.

The first run loads four months of fastlog for six turbines, which takes a while; see the README. With
``--kaggle-dir`` the minute tables are read from the challenge's Kaggle data files instead, and only the turbine
metadata comes from the datapack.

Usage::

    python -m scripts.wake_model_challenge_2026.baseline_training_scores [--kaggle-dir <Kaggle data files>]

Run with ``uv sync --group wake-model-challenge`` first.
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
from floris import FlorisModel

from hot_open.parquet_io import read_parquet
from hot_open.settings import get_out_dir
from hot_open.unpack import unpack_local_meta_data
from hot_open.wake_model_challenge.minute_data import (
    FREE_STREAM_COLS,
    UPSTREAM_SCORED_COL,
    UPSTREAM_YAW_MISALIGNMENT_COL,
    minute_df_for_period,
    pair_minute_df,
    upstream_minute_df,
)
from hot_open.wake_model_challenge.scoring import (
    DOWNSTREAM_POWER_COL,
    LEFT_LOS_COL,
    MIN_UPSTREAM_SCORED_MINUTES_PER_10MIN,
    PAIRS_BY_NAME,
    RIGHT_LOS_COL,
    UPSTREAM_POWER_COL,
    UPSTREAM_SCORED_MINUTES_COL,
    TurbinePair,
    score_training,
    score_training_10min,
    scored_minutes,
)
from hot_open.wake_model_challenge.truth import training_truth_10min, training_truth_from_minutes
from hot_open.wake_model_challenge.zxtm import HUB_HEIGHT_M, LOS_RANGE_M, read_zxtm_minute_means
from scripts.logger import setup_logger
from scripts.wake_model_challenge_2026.hot_floris import (
    fit_ws_scale,
    load_hot_floris_model,
    run_floris_minutes,
    yaw_angles_for,
)
from scripts.wake_model_challenge_2026.make_kaggle_data import ZXTM_FILE, train_10min_file, train_file
from scripts.wake_model_challenge_2026.zxtm_probes import modelled_los_minutes

logger = logging.getLogger(__name__)

TRAINING_START = pd.Timestamp("2026-01-01", tz="UTC")
TRAINING_END_EXCL = pd.Timestamp("2026-05-01", tz="UTC")
PAIR_NAMES = ("T03->T07", "T11->T14", "T07->T04")  # T08 has no 1 Hz power in the datapack
TEN_MINUTE_PAIR_NAMES = ("T07->T08",)
COPY_UPSTREAM = "copy upstream"
FLORIS_EXAMPLE = "FLORIS example"


def copy_upstream_predictions(minutes: pd.DataFrame) -> pd.DataFrame:
    """Return the copy-upstream baseline: the upstream turbine's power, and its nacelle wind speed on both beams."""
    return pd.DataFrame(
        {
            DOWNSTREAM_POWER_COL: minutes[UPSTREAM_POWER_COL],
            LEFT_LOS_COL: minutes["upstream_nacelle_wind_speed_ms"],
            RIGHT_LOS_COL: minutes["upstream_nacelle_wind_speed_ms"],
        }
    )


def floris_predictions(
    minutes: pd.DataFrame, pair: TurbinePair, *, scored: pd.Series, fmodel: FlorisModel, turbine_names: list[str]
) -> pd.DataFrame:
    """Return the FLORIS example's predictions on the ``scored`` minutes of ``minutes``; the other rows are empty.

    ``minutes`` is the pair's training table from ``pair_minute_df``, with the upstream turbine as the free stream.
    """
    wtg = pair.upstream
    filled = minutes.copy()
    filled[FREE_STREAM_COLS] = filled[FREE_STREAM_COLS].ffill().bfill()
    filled[UPSTREAM_YAW_MISALIGNMENT_COL] = filled[UPSTREAM_YAW_MISALIGNMENT_COL].fillna(0.0)

    def yaw_for(df: pd.DataFrame):
        return yaw_angles_for(
            df=df, turbine_names=turbine_names, wtg=wtg, misalignment_col=UPSTREAM_YAW_MISALIGNMENT_COL
        )

    fit_df = minutes.loc[
        minutes[UPSTREAM_SCORED_COL]
        & minutes[FREE_STREAM_COLS].notna().all(axis=1)
        & minutes[UPSTREAM_YAW_MISALIGNMENT_COL].notna()
    ]
    fit_yaw = yaw_for(fit_df)
    k = fit_ws_scale(
        modelled_power_fn=lambda k: run_floris_minutes(
            fmodel, turbine_names=turbine_names, df=fit_df, k=k, yaw_angles=fit_yaw
        )[wtg].to_numpy(),
        measured_power=fit_df[UPSTREAM_POWER_COL],
    )
    logger.info("%s: fitted k=%.4f on %d minutes", wtg, k, len(fit_df))

    df = filled.loc[scored]
    yaw = yaw_for(df)
    predictions = pd.DataFrame(index=minutes.index, columns=[DOWNSTREAM_POWER_COL, LEFT_LOS_COL, RIGHT_LOS_COL])
    predictions = predictions.astype(float)
    power = run_floris_minutes(fmodel, turbine_names=turbine_names, df=df, k=k, yaw_angles=yaw)
    predictions.loc[df.index, DOWNSTREAM_POWER_COL] = power[pair.downstream].to_numpy()
    if pair.lidar:
        lidar_df = df.assign(**{f"{pair.downstream}_yaw_position": df["upstream_consensus_wind_direction_deg"]})
        los = modelled_los_minutes(
            fmodel, turbine_names=turbine_names, df=lidar_df, k=k, yaw_angles=yaw, lidar_wtg=pair.downstream
        )
        predictions.loc[df.index, LEFT_LOS_COL] = los[(LOS_RANGE_M, HUB_HEIGHT_M, "Left")].to_numpy()
        predictions.loc[df.index, RIGHT_LOS_COL] = los[(LOS_RANGE_M, HUB_HEIGHT_M, "Right")].to_numpy()
    return predictions


def baseline_training_scores(
    *,
    metadata_df: pd.DataFrame,
    start_dt: pd.Timestamp = TRAINING_START,
    end_dt_excl: pd.Timestamp = TRAINING_END_EXCL,
    pair_names: tuple[str, ...] = PAIR_NAMES,
    kaggle_dir: Path | None = None,
) -> pd.DataFrame:
    """Return one row per pair and baseline with its ``score_training`` terms.

    The minute tables and the ZXTM minute means are read from the Kaggle data files in ``kaggle_dir`` if it is
    given, and built from the datapack's 1 Hz data otherwise.
    """
    fmodel, turbine_names = load_hot_floris_model(metadata_df)
    los_minutes = read_zxtm_minute_means(kaggle_dir / ZXTM_FILE) if kaggle_dir is not None else None
    rows = []
    for name in pair_names:
        pair = PAIRS_BY_NAME[name]
        if kaggle_dir is not None:
            minutes = read_parquet(kaggle_dir / train_file(pair))
            minutes = minutes.loc[(minutes.index >= start_dt) & (minutes.index < end_dt_excl)]
        else:
            minutes = pair_minute_df(
                minute_df_for_period(
                    [pair.upstream, pair.downstream],
                    free_stream_wtg=pair.upstream,
                    start_dt=start_dt,
                    end_dt_excl=end_dt_excl,
                    allow_missing_days=True,
                ),
                pair=pair,
            )
        truth = training_truth_from_minutes(pair, minute_df=minutes, los_minutes=los_minutes)
        scored = scored_minutes(truth)["power"]
        logger.info("%s: FLORIS example on %d scored minutes", name, int(scored.sum()))
        baselines = {
            COPY_UPSTREAM: copy_upstream_predictions(minutes),
            FLORIS_EXAMPLE: floris_predictions(
                minutes, pair, scored=scored, fmodel=fmodel, turbine_names=turbine_names
            ),
        }
        for baseline, predictions in baselines.items():
            terms = score_training(predictions, truth=truth)
            rows.append(
                {
                    "pair": name,
                    "baseline": baseline,
                    "power_rmse": terms[f"power_rmse_{pair.upstream}"],
                    "power_minutes": terms[f"power_minutes_{pair.upstream}"],
                    "lr_rmse_pct_points": terms.get("lr_rmse_pct_points"),
                    "lidar_blocks": terms.get("lidar_blocks"),
                }
            )
    return pd.DataFrame(rows)


def baseline_training_scores_10min(
    *,
    metadata_df: pd.DataFrame,
    start_dt: pd.Timestamp = TRAINING_START,
    end_dt_excl: pd.Timestamp = TRAINING_END_EXCL,
    pair_names: tuple[str, ...] = TEN_MINUTE_PAIR_NAMES,
    kaggle_dir: Path | None = None,
) -> pd.DataFrame:
    """Return one row per pair and baseline with its ``score_training_10min`` terms.

    For the pairs without 1 Hz downstream power. The FLORIS example is run on every minute of the blocks with
    enough upstream-scored minutes and averaged to 10 minutes; the copy is the upstream turbine's 10-minute mean
    power. The tables are read from ``kaggle_dir`` if it is given, and built from the datapack otherwise.
    """
    fmodel, turbine_names = load_hot_floris_model(metadata_df)
    rows = []
    for name in pair_names:
        pair = PAIRS_BY_NAME[name]
        if kaggle_dir is not None:
            minutes = read_parquet(kaggle_dir / train_file(pair))
            minutes = minutes.loc[(minutes.index >= start_dt) & (minutes.index < end_dt_excl)]
            truth = read_parquet(kaggle_dir / train_10min_file(pair))
            truth = truth.loc[(truth.index >= start_dt) & (truth.index < end_dt_excl)]
        else:
            minutes = upstream_minute_df(pair, start_dt=start_dt, end_dt_excl=end_dt_excl, allow_missing_days=True)
            truth = training_truth_10min(pair, start_dt=start_dt, end_dt_excl=end_dt_excl, minute_df=minutes)
        blocks = truth.index[truth[UPSTREAM_SCORED_MINUTES_COL] >= MIN_UPSTREAM_SCORED_MINUTES_PER_10MIN]
        in_blocks = pd.Series(minutes.index.floor("10min").isin(blocks), index=minutes.index)
        logger.info(
            "%s: FLORIS example on %d minutes of %d blocks; those where the downstream turbine makes power are scored",
            name,
            int(in_blocks.sum()),
            len(blocks),
        )
        floris = floris_predictions(minutes, pair, scored=in_blocks, fmodel=fmodel, turbine_names=turbine_names)
        baselines = {
            COPY_UPSTREAM: truth[[UPSTREAM_POWER_COL]].rename(columns={UPSTREAM_POWER_COL: DOWNSTREAM_POWER_COL}),
            FLORIS_EXAMPLE: floris[[DOWNSTREAM_POWER_COL]].resample("10min").mean(),
        }
        for baseline, predictions in baselines.items():
            terms = score_training_10min(predictions, truth_10min=truth)
            rows.append(
                {
                    "pair": name,
                    "baseline": baseline,
                    "power_rmse_10min": terms[f"power_rmse_10min_{pair.upstream}"],
                    "power_blocks_10min": terms[f"power_blocks_10min_{pair.upstream}"],
                }
            )
    return pd.DataFrame(rows)


def markdown_table(scores: pd.DataFrame) -> str:
    """Return ``scores`` as the markdown table of the README."""
    lines = [
        "| Pair | Baseline | Power RMSE | Scored minutes | L−R RMSE | Scored blocks |",
        "|---|---|---|---|---|---|",
    ]
    for row in scores.itertuples():
        has_lr = pd.notna(row.lr_rmse_pct_points)
        lr = f"{row.lr_rmse_pct_points:.1f} pp" if has_lr else "-"
        blocks = f"{int(row.lidar_blocks):,}" if has_lr else "-"
        pair = row.pair.replace("->", " → ")
        lines.append(f"| {pair} | {row.baseline} | {row.power_rmse:.3f} | {row.power_minutes:,} | {lr} | {blocks} |")
    return "\n".join(lines)


def markdown_table_10min(scores: pd.DataFrame) -> str:
    """Return ``baseline_training_scores_10min``'s ``scores`` as the markdown table of the README."""
    lines = ["| Pair | Baseline | 10-minute power RMSE | Scored blocks |", "|---|---|---|---|"]
    for row in scores.itertuples():
        pair = row.pair.replace("->", " → ")
        lines.append(f"| {pair} | {row.baseline} | {row.power_rmse_10min:.3f} | {row.power_blocks_10min:,} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the README baselines on the public datapack.")
    parser.add_argument("--kaggle-dir", type=Path, default=None, help="folder holding the Kaggle data files")
    args = parser.parse_args()

    out_dir = get_out_dir(dir_name=Path(__file__).stem)
    setup_logger(out_dir / f"{Path(__file__).stem}.log")
    metadata_df = unpack_local_meta_data()
    scores = baseline_training_scores(metadata_df=metadata_df, kaggle_dir=args.kaggle_dir)
    scores_10min = baseline_training_scores_10min(metadata_df=metadata_df, kaggle_dir=args.kaggle_dir)
    for table, file_name in (
        (scores, "baseline_training_scores.csv"),
        (scores_10min, "baseline_training_scores_10min.csv"),
    ):
        logger.info("Writing: %s", out_dir / file_name)
        table.to_csv(out_dir / file_name, index=False)
    print(markdown_table(scores))
    print()
    print(markdown_table_10min(scores_10min))


if __name__ == "__main__":
    main()
