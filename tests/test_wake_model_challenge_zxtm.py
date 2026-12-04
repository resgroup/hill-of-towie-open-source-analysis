from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hot_open.wake_model_challenge import zxtm
from hot_open.wake_model_challenge.zxtm import (
    CONE_CENTRE_HEIGHT_M,
    HALF_ANGLE_DEG,
    HUB_HEIGHT_M,
    LIDAR_BEHIND_ROTOR_M,
    PROBE_RANGES_M,
    RANGE_COL,
    SEGMENT_HEIGHTS_M,
    SIDES,
    NoZxtmDataError,
    left_minus_right,
    load_zxtm_minute_df,
    los_col,
    los_magnitude,
    mean_arc_lateral,
    probe_points,
    probe_points_for_yaws,
    read_zxtm_minute_means,
    write_zxtm_minute_means,
    zxtm_minute_means,
)


def _heights_at(points: pd.DataFrame, range_m: float) -> set[float]:
    return set(points.xs(range_m, level="range_m").index.get_level_values("segment_height_m"))


def test_probes_exist_where_the_measured_data_has_values() -> None:
    """A circle centred 3.2 m above the hub just misses 42.6 m at 64 m range and 26.2 m at 126 m, as the data does.

    The data also has 75.4 m at 48 m range about half the time, when nacelle inclination under load lifts the
    circle the 0.3 m it misses by; that probe is left out.
    """
    points = probe_points(rotor_x=0.0, rotor_y=0.0, yaw_pos_deg=0.0)

    assert _heights_at(points, 48.0) == {59.0}
    assert _heights_at(points, 64.0) == {59.0, 75.4}
    assert _heights_at(points, 85.0) == {42.6, 59.0, 75.4}
    assert _heights_at(points, 126.0) == {42.6, 59.0, 75.4, 91.8}
    assert _heights_at(points, 208.0) == set(SEGMENT_HEIGHTS_M)


def test_one_probe_per_segment_and_side() -> None:
    """The probe table is keyed like the measured minute table, with both sides at every reached segment."""
    points = probe_points(rotor_x=0.0, rotor_y=0.0, yaw_pos_deg=0.0)

    assert points.index.names == ["range_m", "segment_height_m", "side"]
    assert not points.index.duplicated().any()
    assert set(points.index.get_level_values("side")) == set(SIDES)
    assert (points.xs("Left", level="side").index == points.xs("Right", level="side").index).all()


def test_mean_arc_lateral_matches_the_mean_over_scan_angle() -> None:
    """The modelled lateral position is the mean over evenly spaced scan angles of the arc within the segment.

    This matches the ZXTM's mean sample position only if every sample in the segment is valid; the model takes
    that as an approximation.
    """
    radius = 30.0
    angles = np.linspace(-np.pi / 2, np.pi / 2, 200_001)
    for up in (-29.0, -10.0, 0.0, 12.0, 25.0):
        in_segment = np.abs(radius * np.sin(angles) - up) <= 8.2
        expected = (radius * np.cos(angles[in_segment])).mean()
        assert mean_arc_lateral(radius=radius, up=up) == pytest.approx(expected, abs=1e-3)


def test_probe_sits_at_the_mean_lateral_position_of_its_segment() -> None:
    """Facing north, a probe is R - 0.8 m north of the rotor and at its segment's mean arc offset east or west.

    The middle segments sit close to where the circle crosses their height; the top and bottom ones further in.
    """
    points = probe_points(rotor_x=0.0, rotor_y=0.0, yaw_pos_deg=0.0)
    radius = 208.0 * np.tan(np.deg2rad(HALF_ANGLE_DEG))

    for height in SEGMENT_HEIGHTS_M:
        up = height - CONE_CENTRE_HEIGHT_M
        lateral = mean_arc_lateral(radius=radius, up=up)
        crossing = np.sqrt(radius**2 - up**2)
        assert points.loc[(208.0, height, "Right"), "x"] == pytest.approx(lateral)
        assert points.loc[(208.0, height, "Left"), "x"] == pytest.approx(-lateral)
        assert points.loc[(208.0, height, "Right"), "y"] == pytest.approx(208.0 - LIDAR_BEHIND_ROTOR_M)
        assert points.loc[(208.0, height, "Right"), "z"] == pytest.approx(height)
        assert crossing - 1.0 < lateral < crossing
    assert points.loc[(126.0, 91.8, "Right"), "x"] < np.sqrt((126.0 * np.tan(np.deg2rad(15.0))) ** 2 - 29.6**2) - 2.0


def test_right_probe_is_to_the_right_looking_upwind() -> None:
    """Facing north the right probe is east; facing east it is south."""
    north = probe_points(rotor_x=0.0, rotor_y=0.0, yaw_pos_deg=0.0)
    east = probe_points(rotor_x=0.0, rotor_y=0.0, yaw_pos_deg=90.0)

    assert (north.xs("Right", level="side")["x"] > 0).all()
    assert (north.xs("Left", level="side")["x"] < 0).all()
    assert (north["y"] > 0).all()
    assert (east.xs("Right", level="side")["y"] < 0).all()
    assert (east["x"] > 0).all()


def test_beams_are_15_degrees_off_the_axis_from_the_optical_head() -> None:
    """Every mean beam is cos 15 deg along the axis and points from the optical head towards its probe."""
    yaw = np.deg2rad(33.0)
    axis = np.array([np.sin(yaw), np.cos(yaw), 0.0])
    head = np.array([10.0, 20.0, CONE_CENTRE_HEIGHT_M]) - LIDAR_BEHIND_ROTOR_M * axis
    points = probe_points(rotor_x=10.0, rotor_y=20.0, yaw_pos_deg=33.0)
    offset = points[["x", "y", "z"]].to_numpy() - head
    beam = points[["beam_x", "beam_y", "beam_z"]].to_numpy()
    ranges = points.index.get_level_values("range_m").to_numpy()

    np.testing.assert_allclose(offset @ axis, ranges)
    np.testing.assert_allclose(beam @ axis, np.cos(np.deg2rad(HALF_ANGLE_DEG)))
    np.testing.assert_allclose(beam, offset / (ranges / np.cos(np.deg2rad(HALF_ANGLE_DEG)))[:, None])


def test_wind_along_the_axis_gives_u_cos_15_on_every_probe() -> None:
    """With the wind along the cone axis every beam sees the same u cos 15 deg, whatever its height."""
    points = probe_points(rotor_x=0.0, rotor_y=0.0, yaw_pos_deg=200.0)

    los = los_magnitude(u=8.0, wd_deg=200.0, points=points)

    np.testing.assert_allclose(los, 8.0 * np.cos(np.deg2rad(HALF_ANGLE_DEG)))


def test_probe_points_for_yaws_matches_probe_points_one_yaw_at_a_time() -> None:
    """The vectorised probes must be exactly the single-yaw probes stacked, with LOS computed row by row."""
    yaws = pd.Series(
        [200.0, 215.5, 359.0],
        index=pd.date_range("2026-02-20", periods=3, freq="1min", tz="UTC", name="timestamp_utc"),
    )
    wds = np.array([205.0, 210.0, 5.0])

    points = probe_points_for_yaws(rotor_x=10.0, rotor_y=20.0, yaw_pos_deg=yaws)
    n_probes = len(probe_points(rotor_x=0.0, rotor_y=0.0, yaw_pos_deg=0.0))
    los = los_magnitude(u=8.0, wd_deg=np.repeat(wds, n_probes), points=points)

    assert points.index.names == ["timestamp_utc", "range_m", "segment_height_m", "side"]
    for (timestamp, yaw), wd in zip(yaws.items(), wds, strict=True):
        single = probe_points(rotor_x=10.0, rotor_y=20.0, yaw_pos_deg=yaw)
        pd.testing.assert_frame_equal(pd.DataFrame(points.xs(timestamp, level="timestamp_utc")), single)
        np.testing.assert_allclose(
            los[points.index.get_level_values(0) == timestamp], los_magnitude(u=8.0, wd_deg=wd, points=single)
        )


def test_wind_from_the_right_of_the_axis_reads_faster_on_the_right_beam() -> None:
    """Pins the LOS projection sign: wind from the right of the axis lines up better with the right beam."""
    points = probe_points(rotor_x=0.0, rotor_y=0.0, yaw_pos_deg=0.0)
    los = pd.Series(los_magnitude(u=8.0, wd_deg=10.0, points=points), index=points.index)

    for range_m in (48.0, 85.0, 208.0):
        assert los[(range_m, HUB_HEIGHT_M, "Right")] > los[(range_m, HUB_HEIGHT_M, "Left")]


T0 = pd.Timestamp("2026-02-20 01:00", tz="UTC")
HUB_LEFT_126 = (126.0, 59.0, "Left")


def _stays(*stays: tuple[float, float, list[float]]) -> pd.DataFrame:
    """ZXTM rows from (start second, range, values) stays, one row a second, every LOS column set to the value."""
    rows = [
        (T0 + pd.Timedelta(seconds=start_s + i, milliseconds=300), range_m, value)
        for start_s, range_m, values in stays
        for i, value in enumerate(values)
    ]
    index = pd.DatetimeIndex([row[0] for row in rows])
    return pd.DataFrame(
        {los_col(side=side, height_m=h): [row[2] for row in rows] for side in SIDES for h in SEGMENT_HEIGHTS_M}
        | {RANGE_COL: [row[1] for row in rows]},
        index=index,
    )


def _cycles(n_minutes: int, *, value: float = 6.0) -> list[tuple[float, float, list[float]]]:
    """Six ranges in turn, 5 s each with the first row bad, so two stays per range per minute."""
    return [
        (cycle_s + 5 * k, range_m, [np.nan] + [value] * 4)
        for cycle_s in range(0, 60 * n_minutes, 30)
        for k, range_m in enumerate((10.0, 48.0, 64.0, 85.0, 126.0, 208.0))
    ]


def test_zxtm_minute_means_cover_every_probe_and_minute() -> None:
    """Two full cycles a minute give a value at every range, segment height and side in every minute."""
    means = zxtm_minute_means(_stays(*_cycles(2)))

    assert list(means.index) == [T0, T0 + pd.Timedelta(minutes=1)]
    assert set(means.columns.get_level_values("range_m")) == set(PROBE_RANGES_M)
    assert means.notna().all().all()
    assert means.to_numpy() == pytest.approx(6.0)


def test_minute_mean_weighs_each_stay_equally() -> None:
    """Rows within a stay are near copies, so a stay with one valid row counts as much as one with four."""
    zx_df = _stays((20, 126.0, [np.nan, 4.0, 4.0, 4.0, 4.0]), (25, 48.0, [5.0]), (50, 126.0, [np.nan] * 4 + [10.0]))

    assert zxtm_minute_means(zx_df).loc[T0, HUB_LEFT_126] == pytest.approx(7.0)


def test_minute_with_one_valid_stay_is_nan_however_many_rows() -> None:
    """Five valid rows from one stay are one look at the wind, not enough for a minute."""
    zx_df = _stays((20, 126.0, [6.0] * 5), (25, 48.0, [5.0]), (50, 126.0, [np.nan] * 5))

    assert pd.isna(zxtm_minute_means(zx_df).loc[T0, HUB_LEFT_126])


def test_stay_belongs_to_the_minute_of_its_midpoint() -> None:
    """A stay from 00:58 to 01:00 is in the first minute, its last row included."""
    zx_df = _stays(
        (20, 126.0, [6.0] * 3),
        (25, 48.0, [5.0]),
        (58, 126.0, [6.0] * 3),
        (61, 48.0, [5.0]),
        (70, 126.0, [20.0]),
        (75, 48.0, [5.0]),
        (80, 126.0, [20.0]),
    )

    means = zxtm_minute_means(zx_df)

    assert means[HUB_LEFT_126].tolist() == pytest.approx([6.0, 20.0])


def test_rows_after_a_gap_start_a_new_stay_at_the_same_range() -> None:
    """With no rows between them, two runs at one range are still two stays when there is a gap."""
    zx_df = _stays((10, 126.0, [4.0]), (40, 126.0, [10.0] * 4))

    assert zxtm_minute_means(zx_df).loc[T0, HUB_LEFT_126] == pytest.approx(7.0)


def test_left_minus_right_at_hub_height_per_range() -> None:
    """The steering signature uses hub-height segments only, left minus right."""
    columns = pd.MultiIndex.from_tuples(
        [(48.0, 59.0, "Left"), (48.0, 59.0, "Right"), (48.0, 42.6, "Left"), (48.0, 42.6, "Right")],
        names=["range_m", "segment_height_m", "side"],
    )
    df = pd.DataFrame([[7.0, 5.0, 1.0, 9.0]], columns=columns)

    assert left_minus_right(df)[48.0].iloc[0] == pytest.approx(2.0)


def test_load_zxtm_minute_df_keeps_stays_whole_across_the_period_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stay from 00:56 to 01:00 belongs before a period starting at 01:00; its last row must not count after it.

    The loader clips rows to the window asked for, so without a margin that last row would be a stay of its own
    and give the first minute the two stays it needs.
    """
    zx_df = _stays(
        (20, 126.0, [6.0] * 5),
        (25, 48.0, [5.0]),
        (56, 126.0, [6.0] * 5),
        (61, 48.0, [5.0]),
        (90, 126.0, [20.0] * 5),
        (95, 48.0, [5.0]),
    )
    monkeypatch.setattr(
        zxtm,
        "load_zx_lidar_fl_data",
        lambda **kw: zx_df.loc[(zx_df.index >= kw["start_dt"]) & (zx_df.index < kw["end_dt_excl"])],
    )
    start = T0 + pd.Timedelta(minutes=1)

    means = load_zxtm_minute_df(start_dt=start, end_dt_excl=start + pd.Timedelta(minutes=1), lidar_dir=tmp_path)

    assert list(means.index) == [start]
    assert pd.isna(means.loc[start, HUB_LEFT_126])


def test_load_zxtm_minute_df_raises_when_the_period_has_no_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A period without ZXTM files must be a hard error, not an all-NaN frame."""
    monkeypatch.setattr(zxtm, "load_zx_lidar_fl_data", lambda **_: pd.DataFrame())
    start = pd.Timestamp("2026-02-20 01:00", tz="UTC")

    with pytest.raises(NoZxtmDataError, match="no ZXTM 5060 fastlog data"):
        load_zxtm_minute_df(start_dt=start, end_dt_excl=start + pd.Timedelta(hours=1), lidar_dir=tmp_path)


def test_minute_means_round_trip_through_parquet(tmp_path: Path) -> None:
    """The float (range, height, side) columns cannot go to parquet as they are; the helpers must restore them."""
    means = zxtm_minute_means(_stays(*_cycles(2)))
    means.iloc[0, 0] = float("nan")

    write_zxtm_minute_means(means, tmp_path / "means.parquet")
    back = read_zxtm_minute_means(tmp_path / "means.parquet")

    pd.testing.assert_frame_equal(back, means, check_freq=False)
    assert back.loc[T0, HUB_LEFT_126] == means.loc[T0, HUB_LEFT_126]
