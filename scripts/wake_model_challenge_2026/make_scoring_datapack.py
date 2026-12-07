"""Assemble the scoring-day data packs of the Hill of Towie wake steering challenge from a full fastlog Filestore.

Two packs are written under ``--out``, each with a ``manifest.csv`` (relative path, size, sha256) so that packs
made on two machines can be compared:

- ``participant/turbine_fastlog/Filestore/FL/HOT/...``: what participants are given. For each pair's UPSTREAM
  turbine, the ``PARTICIPANT_TAGS`` (the 15 turbine tags and two of the DY tags) on every day of its periods, the
  day before each period and the day after. The ``WITHHELD_TAGS`` (toggle state, wake steering offset, yaw target)
  are never in it. With ``--lidar-source``, ``participant/lidar_data/timeseries/<unit>/`` holds the
  ``PARTICIPANT_LIDARS``: the ZXTM on T07 for the periods where T07 is the upstream turbine, when it looks at T07's
  inflow, and the 10-minute files of the ZX300 ground LiDAR, which stands near T11, for T11's periods.
  ``participant/README.md`` says what the pack holds.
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
- A participant LiDAR's days are every day from ``PARTICIPANT_LIDAR_MARGIN`` before a period of its upstream
  turbine to the same after it, which covers the hour either side that ``scoring_minute_df`` can add. The tool
  refuses to run if one of them is a day of ZXTM files the truth needs, since the ZXTM is then what is scored.
- A turbine can be upstream in one pair and downstream in another. The tool refuses to run if a participant
  turbine-day falls on a day of that turbine's downstream role (its periods' days, the day before and the day
  after), since that would hand out a downstream turbine's data.

Files are copied byte for byte from
``<source Filestore>/FL/HOT/<station>/<YYYY-MM-DD>/FL<station>_<tag>_<YYYY_MM_DD>.prq`` (station = turbine number +
2304509) and ``<lidar source>/timeseries/<unit>/``. A missing source file stops the run with a list of what is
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
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Literal

import pandas as pd

from hot_open.wake_model_challenge.minute_data import MAX_LEAD, MINUTE_TAGS, SERIAL_OFFSET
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
ZX300_UNIT_ID = "2428"
# upstream turbine -> (LiDAR unit, file prefixes) given to participants for that turbine's periods
PARTICIPANT_LIDARS = {"T07": (ZXTM_UNIT_ID, ZXTM_FILE_PREFIXES), "T11": (ZX300_UNIT_ID, ("Wind10_",))}
PARTICIPANT_LIDAR_MARGIN = MAX_LEAD + LOAD_MARGIN
MANIFEST_NAME = "manifest.csv"
README_NAME = "README.md"
INSTRUCTIONS_URL = "https://github.com/resgroup/hill-of-towie-open-source-analysis/blob/main/scripts/wake_model_challenge_2026/README.md"
LIDAR_DESCRIPTIONS = {
    ZXTM_UNIT_ID: "the ZXTM nacelle LiDAR on T07, high-resolution and 10-minute files. T07 is the upstream turbine "
    "in these periods, so it measures the wind arriving at T07",
    ZX300_UNIT_ID: "the ZX300 ground LiDAR about 280 m north of T11, 10-minute files. It measures wind speed and "
    "direction at eleven heights, so it gives shear and veer",
}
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


def lidar_file(*, unit_id: str, prefix: str, day: pd.Timestamp) -> Path:
    """Return a LiDAR unit's file for ``day``, relative to a ``lidar_data`` folder, in the datapack layout."""
    device = f"ZTM{unit_id}" if unit_id == ZXTM_UNIT_ID else unit_id
    return Path("timeseries") / unit_id / f"{prefix}{device}@{day:Y%Y_M%m_D%d}.parquet"


def organiser_lidar_files(pairs: Sequence[TurbinePair] = PAIRS) -> list[Path]:
    """Return the organiser-only ZXTM files, relative to a ``lidar_data`` folder, in the datapack layout."""
    return [
        lidar_file(unit_id=ZXTM_UNIT_ID, prefix=prefix, day=day)
        for day in zxtm_days(pairs)
        for prefix in ZXTM_FILE_PREFIXES
    ]


def participant_lidar_days(pairs: Sequence[TurbinePair] = PAIRS, *, upstream: str) -> list[pd.Timestamp]:
    """Return the days of LiDAR files given to participants for the periods where ``upstream`` is upstream.

    Every day from ``PARTICIPANT_LIDAR_MARGIN`` before a period to the same after it.
    """
    days: set[pd.Timestamp] = set()
    for pair in pairs:
        if pair.upstream != upstream:
            continue
        for start, end_excl in pair.periods:
            days.update(period_days(start - PARTICIPANT_LIDAR_MARGIN, end_excl + PARTICIPANT_LIDAR_MARGIN))
    return sorted(days)


def participant_lidar_files(pairs: Sequence[TurbinePair] = PAIRS) -> list[Path]:
    """Return the participant pack's LiDAR files, relative to its ``lidar_data`` folder: the ``PARTICIPANT_LIDARS``.

    ``ValueError`` is raised if any of them is a ZXTM file of a day the truth needs.
    """
    scored_zxtm_days = set(zxtm_days(pairs))
    files = []
    for upstream, (unit_id, prefixes) in PARTICIPANT_LIDARS.items():
        days = participant_lidar_days(pairs, upstream=upstream)
        leaks = [f"{day:%Y-%m-%d}" for day in days if unit_id == ZXTM_UNIT_ID and day in scored_zxtm_days]
        if leaks:
            msg = f"the participant pack would hold the ZXTM on days it is scored: {', '.join(leaks)}"
            raise ValueError(msg)
        files += [lidar_file(unit_id=unit_id, prefix=prefix, day=day) for day in days for prefix in prefixes]
    return files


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


def _pair_names(pairs: Sequence[TurbinePair], *, upstream: str) -> str:
    return ", ".join(pair.name.replace("->", " -> ") for pair in pairs if pair.upstream == upstream)


def participant_readme(pairs: Sequence[TurbinePair] = PAIRS, *, lidar_units: Collection[str]) -> str:
    """Return the text of the participant pack's ``README_NAME``: what each folder holds and for which pairs.

    ``lidar_units`` are the LiDAR units the pack has files of; the others are not mentioned.
    """
    lidars = [
        (unit_id, _pair_names(pairs, upstream=wtg))
        for wtg, (unit_id, _) in PARTICIPANT_LIDARS.items()
        if unit_id in lidar_units
    ]
    upstream_wtgs = list(dict.fromkeys(pair.upstream for pair in pairs))
    lines = [
        "# Hill of Towie wake steering challenge: scoring-day inputs",
        "",
        f"These are the inputs for the scoring periods. The participant instructions are at {INSTRUCTIONS_URL}",
        "",
        "## `turbine_fastlog/Filestore/FL/HOT/<station>/<date>/`",
        "",
        "1 Hz data of each pair's upstream turbine, in the layout of the public datapack's fastlog: every day of "
        f"its periods, the day before and the day after, with {len(PARTICIPANT_TAGS)} tags.",
        "",
        *(
            f"- {wtg} (station {int(wtg[1:]) + SERIAL_OFFSET}): {_pair_names(pairs, upstream=wtg)}"
            for wtg in upstream_wtgs
        ),
        "",
    ]
    if lidars:
        lines += [
            "## `lidar_data/timeseries/<unit>/`",
            "",
            "LiDAR data on the wind arriving at the upstream turbine of the pairs listed below, in the layout of "
            "the public datapack's `lidar_data`: whole UTC days, every day that one of their periods or the hour "
            "either side of it falls on. It is an input: use it or not.",
            "",
            *(f"- `{unit_id}`, for {names}: {LIDAR_DESCRIPTIONS[unit_id]}." for unit_id, names in lidars),
            "",
        ]
    lines += [
        "## Not here",
        "",
        "The downstream turbines, every other turbine, the toggle, wake steering offset and yaw target tags, and "
        "the ZXTM in the periods where its values are what you predict.",
        "",
        f"`{MANIFEST_NAME}` lists every file with its size and sha256.",
        "",
    ]
    return "\n".join(lines)


def _copy(files: Iterable[Path], *, source_root: Path, dest_root: Path) -> None:
    for file in files:
        dest = dest_root / file
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / file, dest)


def _summary(name: str, manifest: pd.DataFrame) -> str:
    in_filestore = manifest["path"].str.startswith(FILESTORE_SUBDIR.as_posix())
    in_lidar = manifest["path"].str.startswith(LIDAR_SUBDIR.as_posix())
    n_turbine_days = manifest.loc[in_filestore, "path"].str.rsplit("/", n=1).str[0].nunique()
    return (
        f"{name}: {n_turbine_days} turbine-days, {len(manifest)} files "
        f"({int(in_lidar.sum())} of them LiDAR), {int(manifest['size_bytes'].sum()):,} bytes"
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

    ``source_filestore`` holds ``FL/HOT/<station>/<date>/`` and ``lidar_source``, if given, ``timeseries/<unit>/``.
    ``ValueError`` is raised if the participant pack would hold a downstream turbine's data or the ZXTM on a day
    it is scored, ``FileExistsError`` if a pack folder already has files, and ``FileNotFoundError``, listing them,
    if source files are missing, unless ``allow_missing``, which leaves them out with a warning. Nothing is copied
    when it raises.
    """
    participant_root, organiser_root = out_dir / PARTICIPANT_DIR, out_dir / ORGANISER_DIR
    # (pack root, folder in the pack, source folder, files relative to both)
    jobs = [
        (participant_root, FILESTORE_SUBDIR, source_filestore, participant_files(pairs)),
        (organiser_root, FILESTORE_SUBDIR, source_filestore, organiser_fastlog_files(pairs)),
    ]
    if lidar_source is not None:
        jobs.append((participant_root, LIDAR_SUBDIR, lidar_source, participant_lidar_files(pairs)))
        jobs.append((organiser_root, LIDAR_SUBDIR, lidar_source, organiser_lidar_files(pairs)))
    else:
        logger.warning("no --lidar-source: the packs will have no LiDAR files")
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
    lidar_units = set()
    for root, subdir, source, files in jobs:
        present = [file for file in files if (source / file).is_file()]
        _copy(present, source_root=source, dest_root=root / subdir)
        if root == participant_root and subdir == LIDAR_SUBDIR:
            lidar_units = {file.parts[1] for file in present}
    participant_root.mkdir(parents=True, exist_ok=True)
    readme = participant_readme(pairs, lidar_units=lidar_units)
    (participant_root / README_NAME).write_text(readme, encoding="utf-8", newline="\n")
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
    parser.add_argument("--lidar-source", type=Path, default=None, help="lidar_data folder holding timeseries/<unit>")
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
