"""Turbine layout coordinates for the Hill of Towie wake steering challenge."""

import numpy as np
import numpy.typing as npt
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
