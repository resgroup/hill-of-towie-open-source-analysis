"""FLORIS sampled at the ZXTM nacelle LiDAR probes on T07, for the public FLORIS model of HOT.

The ZXTM geometry and the probe positions are in ``hot_open.wake_model_challenge.zxtm``.

The modelled LOS speed is FLORIS's streamwise speed, along the free-stream wind direction, projected onto
each probe's mean beam; FLORIS's cross-flow from wake deflection is ignored. T07 itself is at zero yaw in
FLORIS while the cone follows T07's measured yaw position. Empirical Gauss has no induction zone, so the
modelled 48 m and 64 m probes miss the slow-down in front of T07.

Run with ``uv sync --group wake-model-challenge`` first.
"""

import numpy as np
import numpy.typing as npt
import pandas as pd
from floris import FlorisModel, TimeSeries

from hot_open.wake_model_challenge.zxtm import los_magnitude, probe_points_for_yaws
from scripts.wake_model_challenge_2026.hot_floris import FLORIS_TI_RANGE, PREDICTION_WTG

LOS_BATCH_MINUTES = 30


def modelled_los_minutes(
    fmodel: FlorisModel,
    *,
    turbine_names: list[str],
    df: pd.DataFrame,
    k: float,
    yaw_angles: npt.ArrayLike | None = None,
    lidar_wtg: str = PREDICTION_WTG,
    batch_size: int = LOS_BATCH_MINUTES,
) -> pd.DataFrame:
    """Return modelled |LOS| per minute of ``df``, one column per (range, segment height, side).

    ``df`` has the free-stream columns and ``{lidar_wtg}_yaw_position``; ``yaw_angles`` is as for ``run_floris``.
    The probes move with the lidar turbine's yaw, so every minute has its own points. FLORIS samples the same
    points for every minute of a run, so the minutes go to it ``batch_size`` at a time with all of the batch's
    points, and each minute keeps the values at its own. That is much quicker than a run per minute and gives the
    same numbers; the work per minute grows with ``batch_size``, so a very large batch is slower again.
    """
    if batch_size < 1:
        msg = f"batch_size must be at least 1, got {batch_size}"
        raise ValueError(msg)
    yaw = np.zeros((len(df), len(turbine_names))) if yaw_angles is None else np.asarray(yaw_angles, dtype=float)
    lidar = turbine_names.index(lidar_wtg)
    rotor_x, rotor_y = float(fmodel.layout_x[lidar]), float(fmodel.layout_y[lidar])
    wd = df["upstream_consensus_wind_direction_deg"].to_numpy(dtype=float)
    ws = k * df["upstream_nacelle_wind_speed_ms"].clip(lower=0).to_numpy(dtype=float)
    ti = df["upstream_nacelle_ti"].clip(*FLORIS_TI_RANGE).to_numpy(dtype=float)
    lidar_yaw = df[f"{lidar_wtg}_yaw_position"].reset_index(drop=True)
    batches = []
    columns = None
    for start in range(0, len(df), batch_size):
        batch = slice(start, start + batch_size)
        n_minutes = len(wd[batch])
        fmodel.set(
            wind_data=TimeSeries(wind_directions=wd[batch], wind_speeds=ws[batch], turbulence_intensities=ti[batch]),
            yaw_angles=yaw[batch],
        )
        points = probe_points_for_yaws(rotor_x=rotor_x, rotor_y=rotor_y, yaw_pos_deg=lidar_yaw.iloc[batch])
        n_probes = len(points) // n_minutes
        u_all = fmodel.sample_flow_at_points(points["x"].to_numpy(), points["y"].to_numpy(), points["z"].to_numpy())
        # u_all is (minute, point); points are grouped by minute, so minute i's own points are block i of its row
        u = u_all.reshape(n_minutes, n_minutes, n_probes)[np.arange(n_minutes), np.arange(n_minutes)]
        los = los_magnitude(u=u.ravel(), wd_deg=np.repeat(wd[batch], n_probes), points=points)
        batches.append(los.reshape(n_minutes, n_probes))
        columns = points.index[:n_probes].droplevel(0)
    return pd.DataFrame(np.concatenate(batches), index=df.index, columns=columns)
