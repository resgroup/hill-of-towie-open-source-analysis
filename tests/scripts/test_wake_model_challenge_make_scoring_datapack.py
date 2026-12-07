import hashlib
from pathlib import Path

import pandas as pd
import pytest

from hot_open.wake_model_challenge import minute_data
from hot_open.wake_model_challenge.minute_data import MINUTE_TAGS, TI_WINDOW, fastlog_dir_for
from hot_open.wake_model_challenge.scoring import PAIRS, TurbinePair
from hot_open.wake_model_challenge.zxtm import LOAD_MARGIN
from scripts.wake_model_challenge_2026.make_scoring_datapack import (
    MANIFEST_NAME,
    ORGANISER_TAGS,
    PARTICIPANT_TAGS,
    README_NAME,
    WITHHELD_TAGS,
    fastlog_days,
    make_scoring_datapack,
    organiser_fastlog_files,
    organiser_lidar_files,
    participant_files,
    participant_lidar_days,
    participant_lidar_files,
    participant_readme,
    period_days,
    turbine_days,
    zxtm_days,
)


def _utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def _pair(
    upstream: str, downstream: str, *periods: tuple[str, str], lidar: bool = False, name: str | None = None
) -> TurbinePair:
    return TurbinePair(
        name=name or f"{upstream}->{downstream}",
        upstream=upstream,
        downstream=downstream,
        wd_range_deg=(0.0, 360.0),
        periods=tuple((_utc(start), _utc(end)) for start, end in periods),
        lidar=lidar,
    )


SMALL_PAIRS = (
    _pair("T03", "T07", ("2026-09-01 02:00", "2026-09-01 04:30"), lidar=True),
    _pair("T07", "T08", ("2026-10-10 20:00", "2026-10-11 00:00")),
)


def _days(*texts: str) -> list[pd.Timestamp]:
    return [_utc(text) for text in texts]


def _write_sources(root: Path, files: list[Path]) -> None:
    for file in files:
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_bytes(f"bytes of {file.as_posix()}".encode())


def _source(tmp_path: Path, pairs: tuple[TurbinePair, ...] = SMALL_PAIRS) -> tuple[Path, Path]:
    """Write a fake source Filestore and lidar folder holding every file the packs need, and some they must not."""
    filestore, lidar = tmp_path / "source" / "Filestore", tmp_path / "source" / "lidar_data"
    _write_sources(filestore, [*participant_files(pairs), *organiser_fastlog_files(pairs)])
    _write_sources(lidar, [*organiser_lidar_files(pairs), *participant_lidar_files(pairs)])
    _write_sources(
        filestore,
        [
            Path("FL/HOT/2304512/2026-09-01") / f"FL2304512_{WITHHELD_TAGS[0]}_2026_09_01.prq",
            Path("FL/HOT/2304512/2026-09-03") / "FL2304512_Wtc_TDI_ActPower_Value_2026_09_03.prq",
            Path("FL/HOT/2304510/2026-09-01") / "FL2304510_Wtc_TDI_ActPower_Value_2026_09_01.prq",
        ],
    )
    return filestore, lidar


def test_a_periods_days_are_the_days_it_touches_plus_one_either_side() -> None:
    """An exclusive end at midnight does not touch the next day; the day before and after are always added."""
    assert period_days(_utc("2026-10-10 20:00"), _utc("2026-10-11 00:00")) == _days("2026-10-10")
    assert period_days(_utc("2026-07-30 23:30"), _utc("2026-07-31 07:00")) == _days("2026-07-30", "2026-07-31")
    assert fastlog_days(_utc("2026-10-10 20:00"), _utc("2026-10-11 00:00")) == _days(
        "2026-10-09", "2026-10-10", "2026-10-11"
    )
    assert period_days(pd.Timestamp("2026-10-11 00:30", tz="Europe/London"), _utc("2026-10-11 02:00")) == _days(
        "2026-10-10", "2026-10-11"
    )


def test_participant_pack_is_the_upstream_turbines_17_tags_on_32_turbine_days() -> None:
    """Pins the pack participants were tested on: 12 T03 days, 11 T11 and 9 T07, 17 tags each, 544 files."""
    days = turbine_days(PAIRS, role="upstream")
    files = participant_files()

    assert {wtg: len(wtg_days) for wtg, wtg_days in days.items()} == {"T03": 12, "T11": 11, "T07": 9}
    assert days["T11"] == _days(
        "2026-07-29",
        "2026-07-30",
        "2026-07-31",
        "2026-08-01",
        "2026-09-09",
        "2026-09-10",
        "2026-09-11",
        "2026-09-12",
        "2026-10-15",
        "2026-10-16",
        "2026-10-17",
    )
    assert len(PARTICIPANT_TAGS) == 17
    assert len(files) == len(set(files)) == 544
    assert {file.parts[2] for file in files} == {"2304512", "2304520", "2304516"}
    assert Path("FL/HOT/2304512/2026-09-02/FL2304512_Wtc_TDI_YawPos_Value_2026_09_02.prq") in files
    by_day: dict[Path, set[str]] = {}
    for file in files:
        station, date = file.parts[2], file.parts[3].replace("-", "_")
        by_day.setdefault(file.parent, set()).add(file.name.removeprefix(f"FL{station}_").removesuffix(f"_{date}.prq"))
    assert len(by_day) == 32
    assert all(tags == set(PARTICIPANT_TAGS) for tags in by_day.values())
    assert not any(withheld in file.name for file in files for withheld in WITHHELD_TAGS)
    assert not set(PARTICIPANT_TAGS) & set(WITHHELD_TAGS)


def test_organiser_only_fastlog_is_the_downstream_turbines_with_the_tags_the_truth_reads() -> None:
    """The truth builder reads ``MINUTE_TAGS`` for both turbines, so those are what the downstream ones need."""
    files = organiser_fastlog_files()

    assert {file.parts[2] for file in files} == {"2304516", "2304523", "2304517", "2304513"}  # T07, T14, T08, T04
    assert len(ORGANISER_TAGS) == len(MINUTE_TAGS) == 6
    assert set(ORGANISER_TAGS) <= set(PARTICIPANT_TAGS)
    assert len(files) == sum(len(days) for days in turbine_days(PAIRS, role="downstream").values()) * 6
    assert not set(files) & set(participant_files())


def test_packs_hold_every_day_the_loaders_read() -> None:
    """The truth must build from the packs alone: both loaders' reach past a period must be inside them."""
    upstream, downstream = turbine_days(PAIRS, role="upstream"), turbine_days(PAIRS, role="downstream")
    lidar_days = zxtm_days()
    for pair in PAIRS:
        for start, end_excl in pair.periods:
            fastlog_reach = [(start - TI_WINDOW).floor("D"), (end_excl + TI_WINDOW).floor("D")]
            assert set(fastlog_reach) <= set(upstream[pair.upstream])
            assert set(fastlog_reach) <= set(downstream[pair.downstream])
            if pair.lidar:
                assert {(start - LOAD_MARGIN).floor("D"), (end_excl + LOAD_MARGIN).floor("D")} <= set(lidar_days)


def test_zxtm_days_are_the_lidar_pairs_period_days_and_the_day_before() -> None:
    """The day after is only needed when a period ends within the loader's one-minute margin of midnight."""
    assert zxtm_days(SMALL_PAIRS) == _days("2026-08-31", "2026-09-01")
    ends_at_midnight = (_pair("T03", "T07", ("2026-09-01 22:00", "2026-09-02 00:00"), lidar=True),)
    assert zxtm_days(ends_at_midnight) == _days("2026-08-31", "2026-09-01", "2026-09-02")
    assert [file.as_posix() for file in organiser_lidar_files(SMALL_PAIRS)] == [
        "timeseries/5060/Wind_ZTM5060@Y2026_M08_D31.parquet",
        "timeseries/5060/Wind10_ZTM5060@Y2026_M08_D31.parquet",
        "timeseries/5060/Wind_ZTM5060@Y2026_M09_D01.parquet",
        "timeseries/5060/Wind10_ZTM5060@Y2026_M09_D01.parquet",
    ]
    assert len(zxtm_days()) == 8  # four T03 -> T07 periods, each on one day


def test_refuses_a_participant_pack_holding_a_downstream_turbines_days(tmp_path: Path) -> None:
    """T07 is upstream in one pair and downstream in another; its downstream days must never be handed out."""
    for t07_upstream_period in (("2026-09-01 12:00", "2026-09-01 14:00"), ("2026-09-03 12:00", "2026-09-03 14:00")):
        leaking = (SMALL_PAIRS[0], _pair("T07", "T08", t07_upstream_period))
        with pytest.raises(ValueError, match="T07 2026-09-02"):
            participant_files(leaking)
        with pytest.raises(ValueError, match="downstream turbine of a period"):
            make_scoring_datapack(source_filestore=tmp_path, out_dir=tmp_path / "out", pairs=leaking)
    assert not (tmp_path / "out").exists()
    clear = (SMALL_PAIRS[0], _pair("T07", "T08", ("2026-09-04 12:00", "2026-09-04 14:00")))
    assert len(participant_files(clear)) == 2 * 3 * 17


def test_copies_the_listed_files_byte_for_byte_and_nothing_else(tmp_path: Path) -> None:
    """Each pack must hold exactly its listed files, in the datapack layout, identical to the source."""
    filestore, lidar = _source(tmp_path)
    out = tmp_path / "out"

    make_scoring_datapack(source_filestore=filestore, out_dir=out, lidar_source=lidar, pairs=SMALL_PAIRS)

    def files_under(root: Path) -> set[Path]:
        return {p.relative_to(root) for p in root.rglob("*") if p.is_file()}

    participant_store = out / "participant" / "turbine_fastlog" / "Filestore"
    organiser_store = out / "organiser_only" / "turbine_fastlog" / "Filestore"
    assert files_under(out / "participant") == {
        Path(MANIFEST_NAME),
        Path(README_NAME),
        *(Path("turbine_fastlog/Filestore") / file for file in participant_files(SMALL_PAIRS)),
        *(Path("lidar_data") / file for file in participant_lidar_files(SMALL_PAIRS)),
    }
    assert files_under(organiser_store) == set(organiser_fastlog_files(SMALL_PAIRS))
    assert files_under(out / "organiser_only" / "lidar_data") == set(organiser_lidar_files(SMALL_PAIRS))
    for root, source in ((participant_store, filestore), (organiser_store, filestore)):
        for file in files_under(root):
            assert (root / file).read_bytes() == (source / file).read_bytes()
    assert {file.parts[2] for file in files_under(participant_store)} == {"2304512", "2304516"}
    assert not list(out.rglob(f"*{WITHHELD_TAGS[0]}*"))


def test_truth_builder_finds_each_turbine_in_the_pack_that_holds_it(tmp_path: Path) -> None:
    """``make_scoring_truth`` gets both Filestores; each turbine must resolve to the right one for its period."""
    filestore, lidar = _source(tmp_path)
    out = tmp_path / "out"
    make_scoring_datapack(source_filestore=filestore, out_dir=out, lidar_source=lidar, pairs=SMALL_PAIRS)
    stores = [out / "participant/turbine_fastlog/Filestore", out / "organiser_only/turbine_fastlog/Filestore"]

    for pair in SMALL_PAIRS:
        for start, end_excl in pair.periods:
            for wtg, store in ((pair.upstream, stores[0]), (pair.downstream, stores[1])):
                assert fastlog_dir_for(wtg, day=start, fastlog_dirs=stores) == store
                for day in ((start - TI_WINDOW).floor("D"), (end_excl + TI_WINDOW).floor("D")):
                    assert minute_data._has_day(wtg, day=day, fastlog_dir=store)  # noqa: SLF001


def test_manifest_lists_every_file_with_its_size_and_sha256(tmp_path: Path) -> None:
    """Two machines' packs are compared by manifest, so it must be complete, sorted and independent of the machine."""
    filestore, lidar = _source(tmp_path)
    manifests = {}
    for run in ("a", "b"):
        out = tmp_path / run
        make_scoring_datapack(source_filestore=filestore, out_dir=out, lidar_source=lidar, pairs=SMALL_PAIRS)
        manifests[run] = {name: (out / name / MANIFEST_NAME).read_bytes() for name in ("participant", "organiser_only")}
    assert manifests["a"] == manifests["b"]

    manifest = pd.read_csv(tmp_path / "a" / "participant" / MANIFEST_NAME)
    assert list(manifest.columns) == ["path", "size_bytes", "sha256"]
    assert manifest["path"].is_monotonic_increasing
    assert len(participant_files(SMALL_PAIRS)) == 2 * 3 * 17
    assert len(participant_lidar_files(SMALL_PAIRS)) == 2 * 2
    assert len(manifest) == 2 * 3 * 17 + 2 * 2 + 1
    row = manifest[manifest["path"].str.startswith("turbine_fastlog/")].iloc[0]
    content = (tmp_path / "a" / "participant" / row["path"]).read_bytes()
    assert row["path"].startswith("turbine_fastlog/Filestore/FL/HOT/2304512/2026-08-31/")
    assert row["size_bytes"] == len(content)
    assert row["sha256"] == hashlib.sha256(content).hexdigest()
    organiser = pd.read_csv(tmp_path / "a" / "organiser_only" / MANIFEST_NAME)
    assert organiser["path"].str.startswith("lidar_data/timeseries/5060/").sum() == 4


def test_missing_source_files_stop_the_run_before_anything_is_copied(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A pack with a hole must not be made by accident; with ``allow_missing`` the hole is reported and left."""
    filestore, lidar = _source(tmp_path)
    gone = [participant_files(SMALL_PAIRS)[0], organiser_fastlog_files(SMALL_PAIRS)[-1]]
    for file in gone:
        (filestore / file).unlink()
    (lidar / organiser_lidar_files(SMALL_PAIRS)[0]).unlink()

    with pytest.raises(FileNotFoundError, match="3 source files are missing") as error:
        make_scoring_datapack(
            source_filestore=filestore, out_dir=tmp_path / "out", lidar_source=lidar, pairs=SMALL_PAIRS
        )
    assert all(str(filestore / file) in str(error.value) for file in gone)
    assert not (tmp_path / "out").exists()

    with caplog.at_level("WARNING"):
        manifests = make_scoring_datapack(
            source_filestore=filestore,
            out_dir=tmp_path / "out",
            lidar_source=lidar,
            pairs=SMALL_PAIRS,
            allow_missing=True,
        )
    assert "3 source files are missing" in caplog.text
    assert len(manifests["participant"]) == 2 * 3 * 17 - 1 + 2 * 2 + 1
    assert len(manifests["organiser_only"]) == 2 * 3 * 6 - 1 + 4 - 1


def test_refuses_to_write_into_a_pack_folder_that_already_has_files(tmp_path: Path) -> None:
    """A stale file would end up in the pack and its manifest."""
    filestore, lidar = _source(tmp_path)
    make_scoring_datapack(source_filestore=filestore, out_dir=tmp_path / "out", lidar_source=lidar, pairs=SMALL_PAIRS)

    with pytest.raises(FileExistsError, match="already has files"):
        make_scoring_datapack(source_filestore=filestore, out_dir=tmp_path / "out", pairs=SMALL_PAIRS)


def test_without_a_lidar_source_the_organiser_pack_has_fastlog_only(tmp_path: Path) -> None:
    """The LiDAR source is optional: without it the fastlog packs are still made."""
    filestore, _ = _source(tmp_path)

    manifests = make_scoring_datapack(source_filestore=filestore, out_dir=tmp_path / "out", pairs=SMALL_PAIRS)

    assert len(manifests["organiser_only"]) == 2 * 3 * 6
    assert not (tmp_path / "out" / "organiser_only" / "lidar_data").exists()


def test_a_pack_left_empty_by_allow_missing_gets_an_empty_manifest(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """With ``allow_missing`` a pack can end up with no files, e.g. a participant-only build; that must not crash."""
    filestore = tmp_path / "source" / "Filestore"
    _write_sources(filestore, participant_files(SMALL_PAIRS))

    with caplog.at_level("INFO"):
        manifests = make_scoring_datapack(
            source_filestore=filestore, out_dir=tmp_path / "out", pairs=SMALL_PAIRS, allow_missing=True
        )

    assert len(manifests["participant"]) == 2 * 3 * 17 + 1
    assert manifests["organiser_only"].empty
    assert pd.read_csv(tmp_path / "out" / "organiser_only" / MANIFEST_NAME).empty
    assert "organiser_only: 0 turbine-days, 0 files (0 of them LiDAR), 0 bytes" in caplog.text


def test_participant_lidar_is_the_zxtm_for_t07s_periods_and_the_zx300_10_minute_files_for_t11s() -> None:
    """Participants get the ZXTM where T07 is upstream and the ZX300 for T11, for each period and the hour around it."""
    files = {file.as_posix() for file in participant_lidar_files()}

    assert participant_lidar_days(upstream="T07") == _days(
        "2026-07-18", "2026-07-19", "2026-08-20", "2026-08-21", "2026-10-10", "2026-10-11"
    )
    assert participant_lidar_days(upstream="T11") == _days(
        "2026-07-30", "2026-07-31", "2026-09-10", "2026-09-11", "2026-10-16"
    )
    assert "timeseries/5060/Wind_ZTM5060@Y2026_M10_D10.parquet" in files
    assert "timeseries/5060/Wind10_ZTM5060@Y2026_M10_D10.parquet" in files
    assert "timeseries/2428/Wind10_2428@Y2026_M09_D10.parquet" in files
    assert not [file for file in files if "/Wind_2428@" in file]
    assert len(files) == 6 * 2 + 5
    assert not files & {file.as_posix() for file in organiser_lidar_files()}


def test_refuses_a_participant_pack_holding_the_zxtm_on_a_day_it_is_scored() -> None:
    """T07's ZXTM is the truth of T03 -> T07, so a T07-upstream period on such a day must stop the build."""
    pairs = (
        _pair("T03", "T07", ("2026-09-01 02:00", "2026-09-01 04:30"), lidar=True),
        _pair("T07", "T04", ("2026-09-01 12:00", "2026-09-01 14:00")),
    )

    with pytest.raises(ValueError, match="ZXTM on days it is scored: 2026-09-01"):
        participant_lidar_files(pairs)


def test_participant_readme_says_which_pairs_get_lidar_inputs(tmp_path: Path) -> None:
    """A participant opening the pack must see that the T07 and T11 pairs come with LiDAR inputs, and which."""
    readme = participant_readme(lidar_units={"5060", "2428"})

    assert "- `5060`, for T07 -> T08, T07 -> T04: the ZXTM nacelle LiDAR on T07" in readme
    assert "- `2428`, for T11 -> T14: the ZX300 ground LiDAR" in readme
    assert "- T03 (station 2304512): T03 -> T07" in readme
    assert "lidar_data" not in participant_readme(lidar_units=set())
    assert "`2428`" not in participant_readme(lidar_units={"5060"})
    filestore, lidar = _source(tmp_path)
    make_scoring_datapack(source_filestore=filestore, out_dir=tmp_path / "out", lidar_source=lidar, pairs=SMALL_PAIRS)
    written = (tmp_path / "out" / "participant" / README_NAME).read_text(encoding="utf-8")
    assert written == participant_readme(SMALL_PAIRS, lidar_units={"5060"})
    assert "- `5060`, for T07 -> T08:" in written
    assert "`2428`" not in written


def test_participant_readme_leaves_out_lidar_that_was_not_copied(tmp_path: Path) -> None:
    """With ``allow_missing`` and no LiDAR files at the source, the README must not promise a ``lidar_data`` folder."""
    filestore, lidar = _source(tmp_path)
    for file in participant_lidar_files(SMALL_PAIRS):
        (lidar / file).unlink()

    make_scoring_datapack(
        source_filestore=filestore, out_dir=tmp_path / "out", lidar_source=lidar, pairs=SMALL_PAIRS, allow_missing=True
    )

    assert "lidar_data" not in (tmp_path / "out" / "participant" / README_NAME).read_text(encoding="utf-8")
