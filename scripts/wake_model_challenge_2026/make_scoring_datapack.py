"""Assemble the scoring-day data packs of the Hill of Towie wake steering challenge from a full fastlog Filestore.

Two packs are written under ``--out``, each with a ``manifest.csv`` (relative path, size, sha256) so that packs
made on two machines can be compared:

- ``participant/turbine_fastlog/Filestore/FL/HOT/...``: what participants are given. For each pair's UPSTREAM
  turbine, the ``PARTICIPANT_TAGS`` (the 15 turbine tags and two of the DY tags) on every day of its periods, the
  day before each period and the day after. The ``WITHHELD_TAGS`` (toggle state, wake steering offset, yaw target)
  are never in it.
- ``organiser_only/``: what ``make_scoring_truth.py`` needs beyond the participant pack. Not for participants.
  ``turbine_fastlog/Filestore/FL/HOT/...`` holds each pair's DOWNSTREAM turbine on the same days, with the
  ``ORGANISER_TAGS``: the tags the truth builder reads (``minute_data.MINUTE_TAGS``). With ``--lidar-source``,
  ``lidar_data/timeseries/5060/`` holds the ZXTM ``Wind_`` (fastlog) and ``Wind10_`` (10-minute) files for the
  LiDAR pair's days.

Everything is derived from ``hot_open.wake_model_challenge.scoring.PAIRS``:

- A period's days are every UTC calendar day it touches, from the date of its start to the date of one second
  before its exclusive end. A turbine's fastlog days are those of its periods plus the day before and the day
  after each, because tags are logged on change: the loader reads the day before for the values at midnight and
  the first hour of the day after to close the last day.
- The ZXTM days are the LiDAR pair's period days and the day before each. The truth builder reads the ZXTM from
  ``zxtm.LOAD_MARGIN`` (one minute) before a period to the same after it, so the day after is only included for a
  period that ends within that margin of midnight.
- A turbine can be upstream in one pair and downstream in another. The tool refuses to run if a participant
  turbine-day falls on a day of that turbine's downstream role (its periods' days, the day before and the day
  after), since that would hand out a downstream turbine's data.

Files are copied byte for byte from
``<source Filestore>/FL/HOT/<station>/<YYYY-MM-DD>/FL<station>_<tag>_<YYYY_MM_DD>.prq`` (station = turbine number +
2304509) and ``<lidar source>/timeseries/5060/``. A missing source file stops the run with a list of what is
missing, before anything is copied; ``--allow-missing`` makes it a warning. The pack folders must not exist yet,
or be empty, so that nothing stale gets into a pack.

Usage::

    python -m scripts.wake_model_challenge_2026.make_scoring_datapack \
        --source-filestore <Filestore> --out <dir> [--lidar-source <lidar_data dir>] [--allow-missing]

The truth is then built from ``<dir>`` alone, on any machine, with::

    python -m scripts.wake_model_challenge_2026.make_scoring_truth \
        --fastlog-dir <dir>/participant/turbine_fastlog/Filestore \
        --fastlog-dir <dir>/organiser_only/turbine_fastlog/Filestore \
        --lidar-dir <dir>/organiser_only/lidar_data

Each turbine's period is read from the first ``--fastlog-dir`` that has the turbine's folder for the period's start
day, so an upstream turbine comes from the participant pack and a downstream one from the organiser-only pack.
"""

import argparse
import hashlib
import logging
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

import pandas as pd

from hot_open.wake_model_challenge.minute_data import MINUTE_TAGS, SERIAL_OFFSET
from hot_open.wake_model_challenge.scoring import PAIRS, TurbinePair
from hot_open.wake_model_challenge.zxtm import LOAD_MARGIN, ZXTM_UNIT_ID

logger = logging.getLogger(__name__)

PARTICIPANT_TAGS = (
    "Wtc_TDI_ActLimit_Power",
    "Wtc_TDI_ActPower_Value",
    "Wtc_TDI_AcWindDr_Source",
    "Wtc_TDI_AcWindDr_Value",
    "Wtc_TDI_AcWindSp_AcWindSp",
    "Wtc_TDI_GenState_GenState",
    "Wtc_TDI_MainSRpm_Value",
    "Wtc_TDI_PitcPosA_Value",
    "Wtc_TDI_PitcPosB_Value",
    "Wtc_TDI_PitcPosC_Value",
    "Wtc_TDI_PowerRed_PowerRed",
    "Wtc_TDI_PowerRef_PowerRef",
    "Wtc_TDI_ReactPwr_Value",
    "Wtc_TDI_YawExec_YawExec",
    "Wtc_TDI_YawPos_Value",
    "computed_core_post_processed_consensus_wind_direction_true_degrees",
    "computed_driver_pre_processed_yaw_direction_true_degrees",
)
WITHHELD_TAGS = (
    "computed_driver_post_processed_toggle_state",
    "computed_core_post_processed_core_wake_steering_offset_degrees",
    "computed_driver_post_processed_yaw_target_degrees",
)
TURBINE_TAG_PREFIX = "Wtc_TDI_"
# the tags the truth builder reads, as file tags: the loader drops the prefix of the turbine tags
ORGANISER_TAGS = tuple(tag if tag.startswith("computed_") else f"{TURBINE_TAG_PREFIX}{tag}" for tag in MINUTE_TAGS)

PARTICIPANT_DIR = "participant"
ORGANISER_DIR = "organiser_only"
FILESTORE_SUBDIR = Path("turbine_fastlog") / "Filestore"
LIDAR_SUBDIR = Path("lidar_data")
ZXTM_FILE_PREFIXES = ("Wind_", "Wind10_")
MANIFEST_NAME = "manifest.csv"
ONE_DAY = pd.Timedelta(days=1)

Role = Literal["upstream", "downstream"]


def period_days(start: pd.Timestamp, end_excl: pd.Timestamp) -> list[pd.Timestamp]:
    """Return the UTC midnight of every calendar day the period ``start`` to ``end_excl`` touches."""
    last = (end_excl.tz_convert("UTC") - pd.Timedelta(seconds=1)).floor("D")
    return list(pd.date_range(start.tz_convert("UTC").floor("D"), last, freq="D"))


def fastlog_days(start: pd.Timestamp, end_excl: pd.Timestamp) -> list[pd.Timestamp]:
    """Return ``period_days`` with the day before the first and the day after the last."""
    days = period_days(start, end_excl)
    return [days[0] - ONE_DAY, *days, days[-1] + ONE_DAY]


def turbine_days(pairs: Sequence[TurbinePair], *, role: Role) -> dict[str, list[pd.Timestamp]]:
    """Return the ``fastlog_days`` of every turbine with ``role`` in ``pairs``, over all of its periods, sorted."""
    days: dict[str, set[pd.Timestamp]] = {}
    for pair in pairs:
        wtg = pair.upstream if role == "upstream" else pair.downstream
        for start, end_excl in pair.periods:
            days.setdefault(wtg, set()).update(fastlog_days(start, end_excl))
    return {wtg: sorted(wtg_days) for wtg, wtg_days in days.items()}


def check_no_downstream_data_in_participant_pack(pairs: Sequence[TurbinePair]) -> None:
    """Raise ``ValueError`` if a participant turbine-day is a day of that turbine's downstream role.

    The downstream role's days are its periods' days, the day before and the day after.
    """
    downstream = turbine_days(pairs, role="downstream")
    leaks = [
        f"{wtg} {day:%Y-%m-%d}"
        for wtg, days in turbine_days(pairs, role="upstream").items()
        for day in days
        if day in downstream.get(wtg, [])
    ]
    if leaks:
        msg = (
            "the participant pack would hold data of a turbine on days it is the downstream turbine of a period "
            f"(or the day before or after): {', '.join(leaks)}"
        )
        raise ValueError(msg)


def fastlog_files(days_by_wtg: dict[str, list[pd.Timestamp]], *, tags: Sequence[str]) -> list[Path]:
    """Return the fastlog file of every turbine-day and tag, relative to a Filestore folder, in the datapack layout."""
    files = []
    for wtg, days in sorted(days_by_wtg.items()):
        station = int(wtg[1:]) + SERIAL_OFFSET
        files += [
            Path("FL") / "HOT" / str(station) / f"{day:%Y-%m-%d}" / f"FL{station}_{tag}_{day:%Y_%m_%d}.prq"
            for day in days
            for tag in tags
        ]
    return files


def participant_files(pairs: Sequence[TurbinePair] = PAIRS) -> list[Path]:
    """Return the participant pack's files, relative to its Filestore folder: upstream turbines only.

    ``ValueError`` is raised if any of them would be a downstream turbine's data; see
    ``check_no_downstream_data_in_participant_pack``.
    """
    check_no_downstream_data_in_participant_pack(pairs)
    return fastlog_files(turbine_days(pairs, role="upstream"), tags=PARTICIPANT_TAGS)


def organiser_fastlog_files(pairs: Sequence[TurbinePair] = PAIRS) -> list[Path]:
    """Return the organiser-only fastlog files, relative to its Filestore folder: downstream turbines only."""
    return fastlog_files(turbine_days(pairs, role="downstream"), tags=ORGANISER_TAGS)


def zxtm_days(pairs: Sequence[TurbinePair] = PAIRS) -> list[pd.Timestamp]:
    """Return the days of ZXTM files the truth needs: each LiDAR pair period's days and the day before.

    The day after is added only for a period that ends within ``zxtm.LOAD_MARGIN`` of midnight, which is as far
    past a period's end as the truth builder reads.
    """
    days: set[pd.Timestamp] = set()
    for pair in pairs:
        if not pair.lidar:
            continue
        for start, end_excl in pair.periods:
            in_period = period_days(start, end_excl)
            days.update([in_period[0] - ONE_DAY, *in_period, *period_days(start, end_excl + LOAD_MARGIN)])
    return sorted(days)


def organiser_lidar_files(pairs: Sequence[TurbinePair] = PAIRS) -> list[Path]:
    """Return the organiser-only ZXTM files, relative to a ``lidar_data`` folder, in the datapack layout."""
    return [
        Path("timeseries") / ZXTM_UNIT_ID / f"{prefix}ZTM{ZXTM_UNIT_ID}@{day:Y%Y_M%m_D%d}.parquet"
        for day in zxtm_days(pairs)
        for prefix in ZXTM_FILE_PREFIXES
    ]


def sha256_of(path: Path) -> str:
    """Return the sha256 of the file's bytes as hex."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(pack_root: Path) -> pd.DataFrame:
    """Write ``MANIFEST_NAME`` in ``pack_root`` listing every other file under it, and return it.

    One row per file, sorted by path: the path relative to ``pack_root`` with forward slashes, its size in bytes
    and its sha256. The columns have the same types when the pack is empty.
    """
    paths = sorted(
        (p for p in pack_root.rglob("*") if p.is_file() and p != pack_root / MANIFEST_NAME),
        key=lambda p: p.relative_to(pack_root).as_posix(),
    )
    manifest = pd.DataFrame(
        {
            "path": pd.Series([p.relative_to(pack_root).as_posix() for p in paths], dtype=object),
            "size_bytes": pd.Series([p.stat().st_size for p in paths], dtype="int64"),
            "sha256": pd.Series([sha256_of(p) for p in paths], dtype=object),
        }
    )
    manifest.to_csv(pack_root / MANIFEST_NAME, index=False, lineterminator="\n")
    return manifest


def _copy(files: Iterable[Path], *, source_root: Path, dest_root: Path) -> None:
    for file in files:
        dest = dest_root / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / file, dest)


def _summary(name: str, manifest: pd.DataFrame) -> str:
    in_filestore = manifest["path"].str.startswith(FILESTORE_SUBDIR.as_posix())
    n_turbine_days = manifest.loc[in_filestore, "path"].str.rsplit("/", n=1).str[0].nunique()
    return (
        f"{name}: {n_turbine_days} turbine-days, {len(manifest)} files "
        f"({int((~in_filestore).sum())} of them LiDAR), {int(manifest['size_bytes'].sum()):,} bytes"
    )


def make_scoring_datapack(
    *,
    source_filestore: Path,
    out_dir: Path,
    lidar_source: Path | None = None,
    pairs: Sequence[TurbinePair] = PAIRS,
    allow_missing: bool = False,
) -> dict[str, pd.DataFrame]:
    """Write the participant and organiser-only packs under ``out_dir`` and return each pack's manifest.

    ``source_filestore`` holds ``FL/HOT/<station>/<date>/`` and ``lidar_source``, if given, ``timeseries/5060/``.
    ``ValueError`` is raised if the participant pack would hold a downstream turbine's data, ``FileExistsError``
    if a pack folder already has files, and ``FileNotFoundError``, listing them, if source files are missing,
    unless ``allow_missing``, which leaves them out with a warning. Nothing is copied when it raises.
    """
    participant_root, organiser_root = out_dir / PARTICIPANT_DIR, out_dir / ORGANISER_DIR
    # (pack root, folder in the pack, source folder, files relative to both)
    jobs = [
        (participant_root, FILESTORE_SUBDIR, source_filestore, participant_files(pairs)),
        (organiser_root, FILESTORE_SUBDIR, source_filestore, organiser_fastlog_files(pairs)),
    ]
    if lidar_source is not None:
        jobs.append((organiser_root, LIDAR_SUBDIR, lidar_source, organiser_lidar_files(pairs)))
    else:
        logger.warning("no --lidar-source: the organiser-only pack will have no ZXTM files")
    for root in (participant_root, organiser_root):
        if root.exists() and any(root.iterdir()):
            msg = f"{root} already has files; give an empty --out so nothing stale gets into a pack"
            raise FileExistsError(msg)
    missing = [source / file for _, _, source, files in jobs for file in files if not (source / file).is_file()]
    if missing:
        listing = "\n".join(str(path) for path in missing)
        if not allow_missing:
            msg = f"{len(missing)} source files are missing:\n{listing}"
            raise FileNotFoundError(msg)
        logger.warning("%d source files are missing and are left out:\n%s", len(missing), listing)
    for root, subdir, source, files in jobs:
        _copy([file for file in files if (source / file).is_file()], source_root=source, dest_root=root / subdir)
    manifests = {}
    for name, root in ((PARTICIPANT_DIR, participant_root), (ORGANISER_DIR, organiser_root)):
        root.mkdir(parents=True, exist_ok=True)
        manifests[name] = write_manifest(root)
        logger.info(_summary(name, manifests[name]))
    return manifests


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble the wake steering challenge scoring-day data packs.")
    parser.add_argument("--source-filestore", type=Path, required=True, help="Filestore folder holding FL/HOT/...")
    parser.add_argument("--out", type=Path, required=True, help="folder to write the two packs under")
    parser.add_argument("--lidar-source", type=Path, default=None, help="lidar_data folder holding timeseries/5060")
    parser.add_argument("--allow-missing", action="store_true", help="warn about missing source files and go on")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    make_scoring_datapack(
        source_filestore=args.source_filestore,
        out_dir=args.out,
        lidar_source=args.lidar_source,
        allow_missing=args.allow_missing,
    )


if __name__ == "__main__":
    main()
