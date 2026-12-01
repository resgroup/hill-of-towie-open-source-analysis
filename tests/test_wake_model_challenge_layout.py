import numpy as np
import pandas as pd
import pytest
from geographiclib.geodesic import Geodesic

from hot_open.wake_model_challenge.layout import (
    aligned_wind_direction_and_distance,
    local_east_north,
    turbine_xy,
)

# from the Zenodo turbine metadata
T03_LAT_LON = (57.50206973, -3.088980479)
T07_LAT_LON = (57.50513302, -3.085850762)


def test_local_east_north_keeps_t03_to_t07_distance_and_bearing() -> None:
    """The layout must place T07 about 389 m from T03 at a bearing of about 29 deg, as on the ground."""
    x, y = local_east_north(latitudes=[T03_LAT_LON[0], T07_LAT_LON[0]], longitudes=[T03_LAT_LON[1], T07_LAT_LON[1]])
    dx, dy = x[1] - x[0], y[1] - y[0]
    geodesic = Geodesic.WGS84.Inverse(*T03_LAT_LON, *T07_LAT_LON)

    assert np.hypot(dx, dy) == pytest.approx(geodesic["s12"], abs=0.1)
    assert np.degrees(np.arctan2(dx, dy)) % 360 == pytest.approx(geodesic["azi1"] % 360, abs=0.01)
    assert np.hypot(dx, dy) == pytest.approx(389, abs=5)
    assert np.degrees(np.arctan2(dx, dy)) % 360 == pytest.approx(29, abs=2)


def test_turbine_xy_and_alignment_give_the_t03_to_t07_wake_direction() -> None:
    """T07 is 389 m from T03 on a bearing of 29 deg, so it is straight behind T03 in wind from 209 deg."""
    metadata_df = pd.DataFrame(
        {
            "Name": ["T03", "T07"],
            "Latitude": [T03_LAT_LON[0], T07_LAT_LON[0]],
            "Longitude": [T03_LAT_LON[1], T07_LAT_LON[1]],
        }
    )

    xy = turbine_xy(metadata_df)
    wd, distance = aligned_wind_direction_and_distance(xy, upstream="T03", downstream="T07")

    assert list(xy.index) == ["T03", "T07"]
    assert list(xy.columns) == ["x", "y"]
    assert wd == pytest.approx(209, abs=2)
    assert distance == pytest.approx(389, abs=5)
    back_wd, back_distance = aligned_wind_direction_and_distance(xy, upstream="T07", downstream="T03")
    assert back_wd == pytest.approx((wd + 180) % 360)
    assert back_distance == pytest.approx(distance)
