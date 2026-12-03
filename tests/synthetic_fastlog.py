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
    from pathlib import Path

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


def write_tag_file(filestore: Path, *, wtg: str, tag: str, values: pd.Series) -> None:
    """Write one day's raw fastlog file for ``tag``, as in the datapack; ``values`` has a naive UTC time index."""
    station = int(wtg[1:]) + 2304509
    day = values.index[0]
    prefix = "" if tag.startswith("computed_") else "Wtc_TDI_"
    folder = filestore / "FL" / "HOT" / str(station) / f"{day:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    index_name = "timestamp" if tag.startswith("computed_") else "TimeStamp"
    frame = values.rename(f"{prefix}{tag}").rename_axis(index_name).to_frame()
    frame.to_parquet(folder / f"FL{station}_{prefix}{tag}_{day:%Y_%m_%d}.prq")


def write_filestore_with_a_logging_pause(
    filestore: Path, *, wtg: str, day: str, extra_tags: Sequence[str] = ()
) -> None:
    """Write ``wtg``'s minute-table tags for ``day`` and the day before, with no power or wind speed 00:30 to 00:45.

    The log-on-change tags (``ActLimit_Power``, ``PowerRed_PowerRed`` and each of ``extra_tags``) have one sample at
    00:10 and one at 01:30, so their value at 00:40 depends on whether forward-filling stops at the pause.
    """
    for start in (pd.Timestamp(day) - pd.Timedelta(days=1), pd.Timestamp(day)):
        seconds = pd.date_range(start, periods=2 * 3600, freq="1s", unit="us")
        logging = seconds[(seconds < start + pd.Timedelta(minutes=30)) | (seconds >= start + pd.Timedelta(minutes=45))]
        changes = pd.DatetimeIndex([start + pd.Timedelta(minutes=10), start + pd.Timedelta(minutes=90)]).as_unit("us")
        ramp = np.linspace(0.0, 1.0, len(logging))
        write_tag_file(filestore, wtg=wtg, tag=POWER_COL, values=pd.Series(800.0 + 200.0 * ramp, index=logging))
        write_tag_file(filestore, wtg=wtg, tag=WS_COL, values=pd.Series(8.0 + ramp, index=logging))
        write_tag_file(filestore, wtg=wtg, tag=WD_COL, values=pd.Series(210.0 + 5.0 * ramp, index=logging))
        write_tag_file(filestore, wtg=wtg, tag=YAW_POS_COL, values=pd.Series(208.0 + 5.0 * ramp, index=logging))
        write_tag_file(filestore, wtg=wtg, tag=ACT_LIMIT_COL, values=pd.Series([2300.0, 1500.0], index=changes))
        write_tag_file(filestore, wtg=wtg, tag=POWER_RED_COL, values=pd.Series([0.0, 1.0], index=changes))
        for tag in extra_tags:
            write_tag_file(filestore, wtg=wtg, tag=tag, values=pd.Series([1.0, 0.0], index=changes))
