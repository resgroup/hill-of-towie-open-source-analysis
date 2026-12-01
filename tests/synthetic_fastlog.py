"""Build small synthetic 1 Hz Hill of Towie fastlog frames, shaped like ``load_hot_fl_data`` output."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from hot_open.wake_model_challenge.minute_data import (
    ACT_LIMIT_COL,
    GEN_STATE_COL,
    POWER_COL,
    POWER_RED_COL,
    TOGGLE_COL,
    WD_COL,
    WS_COL,
    YAW_POS_COL,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

PAD = pd.Timedelta(minutes=10)


def one_hz_fl_df(*, wtgs: Sequence[str], start: pd.Timestamp, n_minutes: int) -> pd.DataFrame:
    """1 Hz fastlog for ``wtgs`` where every minute is normal, toggle off and steady at 209 deg.

    Padded by ``PAD`` either side of ``start`` to ``start + n_minutes`` so every TI window in between is full.
    """
    index = pd.date_range(
        start - PAD, start + pd.Timedelta(minutes=n_minutes) + PAD, freq="1s", inclusive="left"
    ).rename("timestamp")
    per_wtg = pd.DataFrame(
        {
            POWER_COL: 800.0,
            WS_COL: np.tile([7.8, 8.2], len(index) // 2),
            GEN_STATE_COL: "LargeOnGrd",
            ACT_LIMIT_COL: 2300.0,
            POWER_RED_COL: 0.0,
            TOGGLE_COL: 0.0,
            WD_COL: 209.0,
            YAW_POS_COL: 209.0,
        },
        index=index,
    )
    return pd.concat({wtg: per_wtg.copy() for wtg in wtgs}, axis=1, names=["device_id", "tag"])


def unpadded(minute_df: pd.DataFrame, *, fl_df: pd.DataFrame) -> pd.DataFrame:
    """Drop the ``PAD`` at either end of a minute frame made from ``fl_df``."""
    return minute_df.loc[(minute_df.index >= fl_df.index[0] + PAD) & (minute_df.index < fl_df.index[-1] - PAD)]
