"""ZXTM nacelle LiDAR geometry and minute means for the Wakes in the Wild wake steering challenge.

``probe_points`` gives the position and mean beam of every ZXTM value in farm coordinates, for any wake model to
sample; ``los_magnitude`` projects a horizontal wind onto those beams. ``zxtm_minute_means`` averages the measured
LOS speeds the way the scorer's truth does, and ``LOS_RANGE_M`` at ``HUB_HEIGHT_M`` is the scored value.

ZXTM geometry and processing, as confirmed by ZX Lidars:

- The ZXTM scans a cone of 15 deg half-angle about T07's rotor axis. It corrects its measurements, the
  high-resolution data included, to zero inclination and roll, so the cone axis is horizontal along T07's
  yaw position.
- The scan circle is centred on the lidar's optical head, 3.2 m above the hub and 0.8 m behind the rotor plane
  (deployment report). ``Range (m)`` is the distance along the cone axis from the optical head, so the scan
  circle at range R has radius R tan 15 deg and is R - 0.8 m ahead of the rotor.
- Rotor segment heights are heights above ground; the rotor spans five 16.4 m segments centred on 59 m. Each
  ``Left`` / ``Right`` LOS speed is interpolated to exactly its segment height from the scan samples in that
  segment, on that side of the axis. Its lateral position is the mean of the positions of the samples used.
- A segment whose height the circle does not reach has no data. Inclination of the nacelle under load moves
  the circle, so a segment near the edge of the circle sometimes has data; 75.4 m at 48 m range, which the
  level circle misses by 0.3 m, has data about half the time. Those segments have no probe.
- The ZXTM is a continuous-wave lidar, so it reports the magnitude of the LOS speed.

Every scan sample is taken as valid and evenly spaced in scan angle, so each probe sits at the mean lateral
offset of the arc of the scan circle within its segment. That is close to where the circle crosses the segment
height for the middle segments, and further inboard for the top and bottom ones. This is an approximation:
samples missing from a segment move the true mean position away from it.

The ZXTM measures one range at a time, about 5 s at each range in turn, so a range is measured for about 10 s of
each minute. Each row is a rolling mean of about 3 s of scans, so the rows of one stay at a range are close to
copies of each other, and a minute mean averages stays, not rows.
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from hot_open.lidar_helpers import load_zx_lidar_fl_data
from hot_open.parquet_io import read_parquet, write_parquet_atomic
from hot_open.settings import get_data_dir

ZXTM_UNIT_ID = "5060"
HALF_ANGLE_DEG = 15.0
HUB_HEIGHT_M = 59.0
LIDAR_ABOVE_HUB_M = 3.2
LIDAR_BEHIND_ROTOR_M = 0.8
CONE_CENTRE_HEIGHT_M = HUB_HEIGHT_M + LIDAR_ABOVE_HUB_M
SEGMENT_HEIGHTS_M = (26.2, 42.6, 59.0, 75.4, 91.8)
SEGMENT_DEPTH_M = 16.4
PROBE_RANGES_M = (48.0, 64.0, 85.0, 126.0, 208.0)
LOS_RANGE_M = 126.0
SIDES = ("Left", "Right")
MIN_STAYS_PER_MINUTE = 2
MAX_ROW_GAP = pd.Timedelta(seconds=3)
LOAD_MARGIN = pd.Timedelta(minutes=1)
RANGE_COL = "Range (m)"
SEGMENT_LEVELS = ["range_m", "segment_height_m", "side"]


def los_col(*, side: str, height_m: float) -> str:
    """Return the ZXTM fastlog column holding the ``side`` LOS speed at rotor segment height ``height_m``."""
    return f"{side} LOS Speed (m/s) at Rotor Segment Height {height_m:.1f}m"


def mean_arc_lateral(*, radius: npt.ArrayLike, up: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the mean lateral offset of one side of the scan circle within the segment centred ``up`` above its centre.

    The segment spans ``up`` +/- half ``SEGMENT_DEPTH_M``, clipped to the circle; the mean is over scan angle,
    so it is the mean sample position only when every sample in the segment is valid.
    """
    r = np.asarray(radius, dtype=float)
    lo = np.clip(np.asarray(up, dtype=float) - SEGMENT_DEPTH_M / 2, -r, r)
    hi = np.clip(np.asarray(up, dtype=float) + SEGMENT_DEPTH_M / 2, -r, r)
    swept = np.arcsin(hi / r) - np.arcsin(lo / r)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(swept > 0, (hi - lo) / swept, np.nan)


def _probe_geometry() -> pd.DataFrame:
    index = pd.MultiIndex.from_product([PROBE_RANGES_M, SEGMENT_HEIGHTS_M, SIDES], names=SEGMENT_LEVELS)
    ranges = index.get_level_values("range_m").to_numpy(dtype=float)
    heights = index.get_level_values("segment_height_m").to_numpy(dtype=float)
    right = np.where(index.get_level_values("side") == "Right", 1.0, -1.0)
    radius = ranges * np.tan(np.deg2rad(HALF_ANGLE_DEG))
    up = heights - CONE_CENTRE_HEIGHT_M
    geometry = pd.DataFrame(
        {
            "range": ranges,
            "ahead": ranges - LIDAR_BEHIND_ROTOR_M,
            "lateral": right * mean_arc_lateral(radius=radius, up=up),
            "z": heights,
            "up": up,
            "distance": ranges / np.cos(np.deg2rad(HALF_ANGLE_DEG)),
        },
        index=index,
    )
    return geometry.loc[np.abs(up) <= radius]


def _points(
    geometry: pd.DataFrame, *, rotor_x: float, rotor_y: float, yaw_rad: npt.NDArray[np.float64]
) -> dict[str, npt.NDArray[np.float64]]:
    sin, cos = np.sin(yaw_rad), np.cos(yaw_rad)
    ahead, lateral, distance = geometry["ahead"].to_numpy(), geometry["lateral"].to_numpy(), geometry["distance"]
    ranges = geometry["range"].to_numpy()
    return {
        "x": rotor_x + ahead * sin + lateral * cos,
        "y": rotor_y + ahead * cos - lateral * sin,
        "z": geometry["z"].to_numpy(),
        "beam_x": (ranges * sin + lateral * cos) / distance.to_numpy(),
        "beam_y": (ranges * cos - lateral * sin) / distance.to_numpy(),
        "beam_z": (geometry["up"] / distance).to_numpy(),
    }


def probe_points(*, rotor_x: float, rotor_y: float, yaw_pos_deg: float) -> pd.DataFrame:
    """Return one probe per (range, segment height, side) the scan circle reaches, in farm coordinates.

    ``rotor_x`` / ``rotor_y`` is the lidar turbine's rotor centre and ``yaw_pos_deg`` the compass direction the
    rotor faces. Each probe carries its mean beam vector, whose component along the cone axis is cos 15 deg.
    """
    geometry = _probe_geometry()
    yaw_rad = np.full(len(geometry), np.deg2rad(yaw_pos_deg))
    return pd.DataFrame(_points(geometry, rotor_x=rotor_x, rotor_y=rotor_y, yaw_rad=yaw_rad), index=geometry.index)


def probe_points_for_yaws(*, rotor_x: float, rotor_y: float, yaw_pos_deg: pd.Series) -> pd.DataFrame:
    """Return ``probe_points`` for every yaw in ``yaw_pos_deg`` at once, e.g. one per minute.

    The index is ``yaw_pos_deg``'s index followed by the (range, segment height, side) levels, so a wake model that
    takes many points can sample them all in one call, and ``los_magnitude`` takes the matching ``u`` and
    ``wd_deg`` arrays row by row.
    """
    geometry = _probe_geometry()
    n_probes = len(geometry)
    yaw_rad = np.repeat(np.deg2rad(yaw_pos_deg.to_numpy(dtype=float)), n_probes)
    tiled = pd.concat([geometry] * len(yaw_pos_deg))
    index = pd.MultiIndex.from_arrays(
        [
            *(np.repeat(yaw_pos_deg.index.get_level_values(i), n_probes) for i in range(yaw_pos_deg.index.nlevels)),
            *(tiled.index.get_level_values(level) for level in SEGMENT_LEVELS),
        ],
        names=[*yaw_pos_deg.index.names, *SEGMENT_LEVELS],
    )
    return pd.DataFrame(_points(tiled, rotor_x=rotor_x, rotor_y=rotor_y, yaw_rad=yaw_rad), index=index)


def los_magnitude(*, u: npt.ArrayLike, wd_deg: npt.ArrayLike, points: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Return |LOS| at ``points`` for a horizontal wind of speed ``u`` blowing from ``wd_deg``.

    ``u`` and ``wd_deg`` are each a single value or one value per row of ``points``.
    """
    wd = np.deg2rad(wd_deg)
    along_beam = -np.sin(wd) * points["beam_x"].to_numpy() - np.cos(wd) * points["beam_y"].to_numpy()
    return np.abs(np.asarray(u, dtype=float) * along_beam)


def zxtm_minute_means(zx_df: pd.DataFrame) -> pd.DataFrame:
    """Return the minute-mean LOS speed per (range, segment height, side) from ZXTM fastlog rows.

    ``zx_df`` is the fastlog indexed by time, bad values NaN. A stay is a run of consecutive rows at one range; its
    value is the mean of its valid rows and it belongs to the minute holding its midpoint. The minute mean is the
    mean of its stays' values, and NaN for a probe-minute with fewer than ``MIN_STAYS_PER_MINUTE`` valid stays.
    """
    cols = [los_col(side=side, height_m=height_m) for height_m in SEGMENT_HEIGHTS_M for side in SIDES]
    times = pd.Series(zx_df.index, index=zx_df.index)
    ranges = zx_df[RANGE_COL]
    stay = (ranges.ne(ranges.shift()) | times.diff().gt(MAX_ROW_GAP)).cumsum().to_numpy()
    stays = zx_df[cols].groupby(stay).mean()
    first, last = times.groupby(stay).min(), times.groupby(stay).max()
    stay_minute = (first + (last - first) / 2).dt.floor("1min")
    stay_range = ranges.groupby(stay).first()
    minutes = pd.date_range(stay_minute.min(), stay_minute.max(), freq="1min", name=zx_df.index.name)
    columns = {}
    for range_m in PROBE_RANGES_M:
        at_range = stays.loc[stay_range == range_m].groupby(stay_minute[stay_range == range_m])
        means, counts = at_range.mean().reindex(minutes), at_range.count().reindex(minutes, fill_value=0)
        for height_m in SEGMENT_HEIGHTS_M:
            for side in SIDES:
                col = los_col(side=side, height_m=height_m)
                columns[(range_m, height_m, side)] = means[col].where(counts[col] >= MIN_STAYS_PER_MINUTE)
    minute_means = pd.DataFrame(columns, index=minutes)
    minute_means.columns = minute_means.columns.set_names(SEGMENT_LEVELS)
    return minute_means


class NoZxtmDataError(ValueError):
    """The ZXTM has no fastlog data in the period asked for."""


def load_zxtm_minute_df(
    *, start_dt: pd.Timestamp, end_dt_excl: pd.Timestamp, lidar_dir: Path | None = None
) -> pd.DataFrame:
    """Load the ZXTM fastlog and return ``zxtm_minute_means`` for ``start_dt`` to ``end_dt_excl``.

    ``lidar_dir`` defaults to ``lidar_data`` in the configured data directory. ``NoZxtmDataError`` is raised if the
    ZXTM has no data in the period. Rows within ``LOAD_MARGIN`` either side are loaded too, so stays that cross
    the period's edges are whole, and the minutes are then trimmed to the period.
    """
    zx_df = load_zx_lidar_fl_data(
        data_dir=lidar_dir or get_data_dir() / "lidar_data",
        lidar_unit_id=ZXTM_UNIT_ID,
        start_dt=start_dt - LOAD_MARGIN,
        end_dt_excl=end_dt_excl + LOAD_MARGIN,
        remove_bad_values=True,
    )
    if zx_df.empty or not ((zx_df.index >= start_dt) & (zx_df.index < end_dt_excl)).any():
        msg = f"no ZXTM {ZXTM_UNIT_ID} fastlog data from {start_dt} to {end_dt_excl}"
        raise NoZxtmDataError(msg)
    minute_means = zxtm_minute_means(zx_df)
    return minute_means.loc[(minute_means.index >= start_dt) & (minute_means.index < end_dt_excl)]


def write_zxtm_minute_means(minute_means: pd.DataFrame, path: Path) -> None:
    """Write ``zxtm_minute_means`` output to parquet at ``path``; read it back with ``read_zxtm_minute_means``."""
    flat = minute_means.copy()
    flat.columns = ["|".join(str(level) for level in col) for col in minute_means.columns]
    write_parquet_atomic(flat, path)


def read_zxtm_minute_means(path: Path) -> pd.DataFrame:
    """Return the minute means written by ``write_zxtm_minute_means``, with their (range, height, side) columns."""
    flat = read_parquet(path)
    parts = [str(col).split("|") for col in flat.columns]
    flat.columns = pd.MultiIndex.from_tuples(
        [(float(part[0]), float(part[1]), part[2]) for part in parts], names=SEGMENT_LEVELS
    )
    return flat


def left_minus_right(df: pd.DataFrame, *, height_m: float = HUB_HEIGHT_M) -> pd.DataFrame:
    """Return left minus right LOS at ``height_m``, one column per range."""

    def side(name: str) -> pd.DataFrame:
        return pd.DataFrame(df.xs((height_m, name), axis=1, level=["segment_height_m", "side"]))

    return side("Left") - side("Right")
