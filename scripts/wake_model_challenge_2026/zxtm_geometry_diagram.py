"""Bird's-eye schematic of the ZXTM LiDAR geometry for the T03 -> T07 pair, for the Kaggle Overview page.

Geometry (bearings, range, half-angle) matches scripts/wake_model_challenge_2026/README.md
"The ZXTM LiDAR on T07" and hot_open.wake_model_challenge.zxtm. Left/Right beam directions are
derived from the true compass bearings (T03 at bearing 209 deg from T07; cone half-angle 15 deg),
then rotated so the T03->T07 axis is horizontal; the sign of the rotation was checked against the
Overview page's rule ("wind direction above 209 deg -> wake on the Left beam's side").

The output PNG is uploaded to the Kaggle Overview page by hand: this script only builds it.
"""

import logging
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from hot_open.settings import get_out_dir
from hot_open.wake_model_challenge.zxtm import HALF_ANGLE_DEG, LIDAR_BEHIND_ROTOR_M, LOS_RANGE_M
from scripts.logger import setup_logger

logger = logging.getLogger(__name__)

SPACING_M = 389.0
ROTOR_DIAMETER_M = 82.0
BEARING_ALIGN_DEG = 209.0  # T03's bearing from T07; also T07's facing (upwind) axis
RANGE_M = LOS_RANGE_M  # distance along the cone axis from the optical head


def bearing_vector(bearing_deg: float) -> np.ndarray:
    """Return the (East, North) unit vector for a compass bearing."""
    r = np.radians(bearing_deg)
    return np.array([np.sin(r), np.cos(r)])


def build_figure() -> plt.Figure:
    t03 = np.array([0.0, 0.0])
    travel_align = (BEARING_ALIGN_DEG + 180) % 360
    t07 = t03 + SPACING_M * bearing_vector(travel_align)

    left_axis = bearing_vector(BEARING_ALIGN_DEG - HALF_ANGLE_DEG)
    right_axis = bearing_vector(BEARING_ALIGN_DEG + HALF_ANGLE_DEG)

    # rotate the true-compass frame so the T03->T07 axis is horizontal, preserving handedness (so Left/Right
    # beam assignments stay physically correct)
    d = t07 - t03
    theta = -np.arctan2(d[1], d[0])
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s], [s, c]])

    def rotate(v: np.ndarray) -> np.ndarray:
        return rotation @ v

    t03, t07 = rotate(t03), rotate(t07)
    left_f, right_f = rotate(left_axis), rotate(right_axis)

    # the optical head is just behind the rotor plane; the range is along the cone axis, so a beam is longer
    apex = t07 + LIDAR_BEHIND_ROTOR_M * np.array([1.0, 0.0])
    beam_length = RANGE_M / np.cos(np.radians(HALF_ANGLE_DEG))
    left_end = apex + beam_length * left_f
    right_end = apex + beam_length * right_f

    fig, ax = plt.subplots(figsize=(11, 6.5))
    plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans"})

    # wake (simplified linear expansion downstream of T03)
    xs = np.linspace(t03[0], t07[0] + 40, 200)
    half_width = ROTOR_DIAMETER_M / 2 + 0.045 * (xs - t03[0])
    ax.fill_between(xs, -half_width, half_width, color="tab:blue", alpha=0.10, zorder=0, label="T03's wake (sketch)")

    # wind arrow
    wind_y = 95
    ax.annotate(
        "",
        xy=(t07[0] - 30, wind_y),
        xytext=(t03[0], wind_y),
        arrowprops={"arrowstyle": "-|>", "color": "0.35", "linewidth": 1.6},
    )
    ax.text(
        (t03[0] + t07[0]) / 2,
        wind_y + 8,
        f"wind direction {BEARING_ALIGN_DEG:.0f}°: the wind blows from T03 towards T07",
        ha="center",
        va="bottom",
        fontsize=11,
        color="0.25",
    )

    # turbines: plan-view rotor as a line across the wind, hub as a dot
    for pos, name, side in [(t03, "T03\n(upstream)", "below"), (t07, "T07\n(downstream)", "below")]:
        half_rotor = ROTOR_DIAMETER_M / 2
        ax.plot(
            [pos[0], pos[0]],
            [-half_rotor, half_rotor],
            color="black",
            linewidth=3,
            solid_capstyle="round",
            zorder=3,
        )
        ax.plot(pos[0], 0, "o", color="black", markersize=5, zorder=4)
        dy = -half_rotor - 14 if side == "below" else half_rotor + 14
        va = "top" if side == "below" else "bottom"
        ax.text(pos[0], dy, name, ha="center", va=va, fontsize=12, fontweight="bold")

    # spacing dimension line (well clear of the turbine name labels)
    dim_y = -135
    ax.annotate("", xy=(t07[0], dim_y), xytext=(t03[0], dim_y), arrowprops={"arrowstyle": "<->", "color": "0.4"})
    ax.text(
        (t03[0] + t07[0]) / 2,
        dim_y - 7,
        f"{SPACING_M:.0f} m ({SPACING_M / ROTOR_DIAMETER_M:.1f} D)",
        ha="center",
        va="top",
        fontsize=11,
        color="0.3",
    )

    # rotor diameter label, at T03 (open space there), well clear of the apex/beams/D label clutter at T07
    ax.annotate(
        "",
        xy=(t03[0] - 18, ROTOR_DIAMETER_M / 2),
        xytext=(t03[0] - 18, -ROTOR_DIAMETER_M / 2),
        arrowprops={"arrowstyle": "<->", "color": "0.4"},
    )
    ax.text(
        t03[0] - 24,
        0,
        f"D = {ROTOR_DIAMETER_M:.0f} m",
        ha="right",
        va="center",
        fontsize=10,
        color="0.3",
        rotation=90,
    )

    # half-angle arc, close to the apex only (keeps the picture to the two measured beams, not the whole cone)
    arc_r = 62
    arc = mpatches.Arc(
        apex,
        2 * arc_r,
        2 * arc_r,
        angle=0,
        theta1=180 - HALF_ANGLE_DEG,
        theta2=180,
        color="tab:orange",
        linewidth=1.5,
    )
    ax.add_patch(arc)
    ax.plot([apex[0], apex[0] - RANGE_M], [apex[1], apex[1]], ":", color="0.45", linewidth=1.2)  # cone axis
    # the scan circle at this range, seen edge-on
    ax.plot([left_end[0], right_end[0]], [left_end[1], right_end[1]], "--", color="0.45", linewidth=1.2)
    mid_angle = np.radians(180 - HALF_ANGLE_DEG / 2)
    ax.text(
        apex[0] + (arc_r + 14) * np.cos(mid_angle),
        apex[1] + (arc_r + 14) * np.sin(mid_angle),
        f"{HALF_ANGLE_DEG:.0f}°",
        ha="center",
        va="center",
        fontsize=10,
        color="tab:orange",
    )

    # the two measured beams at 126 m range, solid and emphasised
    ax.plot([apex[0], left_end[0]], [apex[1], left_end[1]], "-", color="tab:red", linewidth=2.4, zorder=5)
    ax.plot([apex[0], right_end[0]], [apex[1], right_end[1]], "-", color="tab:green", linewidth=2.4, zorder=5)
    ax.plot(*left_end, "o", color="tab:red", markersize=6, zorder=6)
    ax.plot(*right_end, "o", color="tab:green", markersize=6, zorder=6)

    ax.text(left_end[0] - 8, left_end[1] - 14, "Left beam", ha="right", va="top", fontsize=11, color="tab:red")
    ax.text(right_end[0] - 8, right_end[1] + 14, "Right beam", ha="right", va="bottom", fontsize=11, color="tab:green")

    # range label, under the cone axis it is measured along, clear of both beams
    ax.text(apex[0] - 88, -3, f"{RANGE_M:.0f} m range", ha="center", va="top", fontsize=10, color="0.3")

    # LOS definition callout
    ax.annotate(
        "LOS (line-of-sight) speed:\nthe wind speed along the beam\n(one number, never negative,\n"
        "not the full wind vector)",
        xy=(left_end[0] + (apex[0] - left_end[0]) * 0.3, left_end[1] + (apex[1] - left_end[1]) * 0.3),
        xytext=(150, -68),
        ha="center",
        va="top",
        fontsize=10,
        color="0.15",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "0.6"},
        arrowprops={"arrowstyle": "->", "color": "0.3", "relpos": (1.0, 0.5)},
    )

    # rule callout: which beam sees the wake, and the Left/Right viewing convention
    ax.text(
        t03[0] - 10,
        155,
        "Left/Right are seen from T07's nacelle looking upwind.\n"
        f"If the wind is above {BEARING_ALIGN_DEG:.0f}°, the wake shows up on the Left beam;\n"
        f"below {BEARING_ALIGN_DEG:.0f}°, on the Right beam.",
        ha="left",
        va="top",
        fontsize=10.5,
        color="0.2",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fff6e6", "edgecolor": "tab:orange"},
    )

    # ZXTM label, pointing at the optical head (apex), clear of the D arrow and the hub dot
    ax.annotate(
        "ZXTM LiDAR on\nT07's nacelle",
        xy=(apex[0] + 3, -3),
        xytext=(apex[0] + 45, -70),
        ha="left",
        va="top",
        fontsize=10.5,
        arrowprops={"arrowstyle": "->", "color": "0.3"},
    )

    ax.set_xlim(-60, 495)
    ax.set_ylim(-190, 190)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        "The ZXTM LiDAR on T07: looking upwind into T03's wake (bird's eye view, to scale)",
        fontsize=12.5,
        pad=14,
    )
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out_dir = get_out_dir(dir_name=Path(__file__).stem)
    setup_logger(out_dir / f"{Path(__file__).stem}.log")
    plot_path = out_dir / "zxtm_lidar_geometry.png"
    build_figure().savefig(plot_path, dpi=200, facecolor="white")
    logger.info("Wrote: %s", plot_path)
