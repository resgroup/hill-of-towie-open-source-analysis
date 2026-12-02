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

from hot_open.wake_model_challenge.zxtm import los_magnitude, probe_points
from scripts.wake_model_challenge_2026.hot_floris import FLORIS_TI_RANGE, PREDICTION_WTG


def modelled_los_minutes(
    fmodel: FlorisModel,
    *,
    turbine_names: list[str],
    df: pd.DataFrame,
    k: float,
    yaw_angles: npt.ArrayLike | None = None,
    lidar_wtg: str = PREDICTION_WTG,
) -> pd.DataFrame:
    """Return modelled |LOS| per minute of ``df``, one column per (range, segment height, side).

    ``df`` has the free-stream columns and ``{lidar_wtg}_yaw_position``; ``yaw_angles`` is as for ``run_floris``.
    FLORIS runs one minute at a time because the probes move with the lidar turbine's yaw.
    """
    yaw = np.zeros((len(df), len(turbine_names))) if yaw_angles is None else np.asarray(yaw_angles, dtype=float)
    lidar = turbine_names.index(lidar_wtg)
    rotor_x, rotor_y = float(fmodel.layout_x[lidar]), float(fmodel.layout_y[lidar])
    rows = {}
    for i, (timestamp, row) in enumerate(df.iterrows()):
        fmodel.set(
            wind_data=TimeSeries(
                wind_directions=np.array([row["wd"]]),
                wind_speeds=np.array([k * max(row["ws_raw"], 0.0)]),
                turbulence_intensities=np.clip([row["ti"]], *FLORIS_TI_RANGE),
            ),
            yaw_angles=yaw[i : i + 1],
        )
        points = probe_points(rotor_x=rotor_x, rotor_y=rotor_y, yaw_pos_deg=row[f"{lidar_wtg}_yaw_position"])
        u = fmodel.sample_flow_at_points(points["x"].to_numpy(), points["y"].to_numpy(), points["z"].to_numpy())[0]
        rows[timestamp] = pd.Series(los_magnitude(u=u, wd_deg=row["wd"], points=points), index=points.index)
    return pd.concat(rows, axis=1).T.rename_axis(df.index.name)
