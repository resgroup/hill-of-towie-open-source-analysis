"""Turbine layout coordinates for the Wakes in the Wild wake steering challenge."""

import numpy as np
import numpy.typing as npt
import pandas as pd
from geographiclib.geodesic import Geodesic


def local_east_north(
    *, latitudes: npt.ArrayLike, longitudes: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return east and north coordinates in metres, with the minimum easting and northing at 0.

    Points are placed by their WGS84 geodesic distance and bearing from the centroid of all points
    (an azimuthal equidistant projection), so north is true north.
    """
    lats = np.asarray(latitudes, dtype=float)
    lons = np.asarray(longitudes, dtype=float)
    centroid = (float(lats.mean()), float(lons.mean()))
    east = np.empty(len(lats))
    north = np.empty(len(lats))
    for i, (lat, lon) in enumerate(zip(lats, lons, strict=True)):
        result = Geodesic.WGS84.Inverse(centroid[0], centroid[1], lat, lon)
        east[i] = result["s12"] * np.sin(np.radians(result["azi1"]))
        north[i] = result["s12"] * np.cos(np.radians(result["azi1"]))
    return east - east.min(), north - north.min()


def turbine_xy(metadata_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the ``x`` (east) and ``y`` (north) position of every turbine in metres, indexed by turbine name.

    ``metadata_df`` has ``Name``, ``Latitude`` and ``Longitude`` columns; the default is the datapack's turbine
    metadata from ``unpack_local_meta_data``. The coordinates are those of ``local_east_north``.
    """
    if metadata_df is None:
        from hot_open.unpack import unpack_local_meta_data  # noqa: PLC0415

        metadata_df = unpack_local_meta_data()
    x, y = local_east_north(latitudes=metadata_df["Latitude"], longitudes=metadata_df["Longitude"])
    return pd.DataFrame({"x": x, "y": y}, index=pd.Index(metadata_df["Name"], name="Name"))


def aligned_wind_direction_and_distance(xy: pd.DataFrame, *, upstream: str, downstream: str) -> tuple[float, float]:
    """Return the wind direction that puts ``downstream`` directly behind ``upstream``, and their spacing in metres.

    ``xy`` is as from ``turbine_xy``; the direction is in degrees, the direction the wind comes from.
    """
    names = list(xy.index)
    positions = xy[["x", "y"]].to_numpy(dtype=float)
    dx, dy = positions[names.index(upstream)] - positions[names.index(downstream)]
    return float(np.degrees(np.arctan2(dx, dy)) % 360), float(np.hypot(dx, dy))
