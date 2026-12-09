import contextlib
import csv
import io
import json
import os
import shutil
import tempfile
import unittest
import zipfile
from collections import namedtuple
from pathlib import Path
from unittest import mock

import duckdb

import update_database


OBSERVATION_HEADER = [
    "id",
    "decimalLatitude",
    "decimalLongitude",
    "taxonID",
    "taxonRank",
    "eventDate",
]
OBSERVATION_ROWS = [
    OBSERVATION_HEADER,
    ["1", "37.12345", "-122.98765", "10", "species", "2025-02-03T12:00:00Z"],
    ["2", "999", "-122", "10", "species", "2025-02-04"],
]
TAXONOMY_ROWS = [
    ["taxonID", "parentNameUsageID", "scientificName"],
    ["https://www.inaturalist.org/taxa/10", "", "Root"],
    [
        "https://www.inaturalist.org/taxa/11",
        "https://www.inaturalist.org/taxa/10",
        "Child",
    ],
]
DiskUsage = namedtuple("DiskUsage", "total used free")
PLENTY = DiskUsage(10**15, 0, 10**15)


def write_zip(
    path: Path,
    member: str,
    rows: list[list[str]],
    *,
    compression: int = zipfile.ZIP_DEFLATED,
    bom: bool = False,
) -> None:
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    data = ("﻿" if bom else "") + text.getvalue()
    with zipfile.ZipFile(path, "w", compression=compression) as archive:
        archive.writestr(member, data.encode("utf-8"))


def read_parquet(path: Path, order: str = "") -> list[tuple]:
    connection = duckdb.connect()
    try:
        return connection.execute(f"SELECT * FROM '{path}' {order}").fetchall()
    finally:
        connection.close()


class DatabaseUpdaterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory)
        patcher = mock.patch.object(update_database, "status")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_update_builds_both_databases_and_cleans_inputs(self) -> None:
        directory = self.directory
        observations_zip = directory / update_database.OBSERVATIONS_ARCHIVE_NAME
        taxonomy_zip = directory / update_database.TAXONOMY_ARCHIVE_NAME
        write_zip(observations_zip, "nested/observations.csv", OBSERVATION_ROWS)
        write_zip(taxonomy_zip, "taxa.csv", TAXONOMY_ROWS)
        cache_path = directory / "taxon_cache.json"
        cache_path.write_text(
            json.dumps({"Root": 10, "Root_descendants": [10, 11]}),
            encoding="utf-8",
        )

        observation_stats, taxonomy_stats = update_database.update_databases(
            observations_zip, taxonomy_zip, directory
        )

        self.assertEqual(observation_stats["rows"], 1)
        self.assertEqual(taxonomy_stats["rows"], 2)
        self.assertFalse(observations_zip.exists())
        self.assertFalse(taxonomy_zip.exists())
        self.assertEqual(
            json.loads(cache_path.read_text(encoding="utf-8")), {"Root": 10}
        )
        # Nothing is extracted, and no staging or DuckDB directory is left.
        self.assertEqual(
            sorted(path.name for path in directory.iterdir()),
            [
                update_database.GBIF_BASE_NAME,
                "observations.parquet",
                "taxon_cache.json",
                "taxonomy.parquet",
            ],
        )

        observation = read_parquet(directory / "observations.parquet")[0]
        taxonomy = read_parquet(directory / "taxonomy.parquet", "ORDER BY id")
        self.assertEqual(observation[0], 1)
        self.assertEqual(str(observation[1]), "37.123")
        self.assertEqual(str(observation[2]), "-122.988")
        self.assertEqual(taxonomy, [(10, None), (11, 10)])

    def test_csv_is_streamed_with_bom_quoted_newlines_and_extra_columns(self) -> None:
        archive = self.directory / "observations.zip"
        rows = [
            ["gbifID", "id", "occurrenceRemarks", "decimalLatitude",
             "decimalLongitude", "taxonID", "taxonRank", "eventDate"],
            ["70", "1", 'two\nlines, "quoted"', "10.0", "20.0", "5", "species", "2024-07-01"],
            ["71", "2", "", "11.0", "21.0", "6", "", "2024-07-02"],
            ["72", "3", "no taxon", "12.0", "22.0", "", "genus", "2024-07-03"],
        ]
        write_zip(archive, "observations.csv", rows, bom=True)
        output = self.directory / "out"

        stats, taxonomy_stats = update_database.update_databases(archive, None, output)

        self.assertEqual(stats["rows"], 2)
        self.assertIsNone(taxonomy_stats)
        result = read_parquet(output / update_database.GBIF_BASE_NAME, "ORDER BY id")
        self.assertEqual([(row[0], row[3], row[4]) for row in result], [(1, 5, "species"), (2, 6, None)])
        self.assertFalse((output / "taxonomy.parquet").exists())

    def test_incomplete_archive_has_actionable_error(self) -> None:
        archive = self.directory / "incomplete.zip"
        archive.write_bytes(b"PK\x03\x04partial")

        with self.assertRaisesRegex(update_database.UpdateError, "still downloading"):
            update_database.require_member_columns(archive, "observations.csv", {"id"})

    def test_damaged_archive_fails_and_keeps_the_installed_database(self) -> None:
        good = self.directory / "good.zip"
        write_zip(good, "observations.csv", OBSERVATION_ROWS)
        output = self.directory / "out"
        update_database.update_databases(good, None, output)
        installed = (output / "observations.parquet").read_bytes()

        damaged = self.directory / "damaged.zip"
        write_zip(damaged, "observations.csv", OBSERVATION_ROWS, compression=zipfile.ZIP_STORED)
        data = bytearray(damaged.read_bytes())
        position = data.index(b"37.12345")
        data[position] = ord("4")  # same length, so only the CRC check notices
        damaged.write_bytes(bytes(data))

        with self.assertRaisesRegex(update_database.UpdateError, "CRC"):
            update_database.update_databases(damaged, None, output)
        self.assertEqual((output / "observations.parquet").read_bytes(), installed)
        self.assertTrue(damaged.exists())


class ArchiveCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory)

    def test_damaged_member_header_is_an_update_error(self) -> None:
        archive = self.directory / "observations.zip"
        write_zip(archive, "observations.csv", OBSERVATION_ROWS)
        data = bytearray(archive.read_bytes())
        data[0:4] = b"XXXX"  # local file header signature; central directory intact
        archive.write_bytes(bytes(data))
        with self.assertRaisesRegex(update_database.UpdateError, "Could not open observations.csv"):
            update_database.require_member_columns(archive, "observations.csv", {"id"})

    def test_min_free_gb_must_be_finite_and_nonnegative(self) -> None:
        for bad in ("nan", "inf", "-1", "lots"):
            with self.subTest(bad), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    update_database.main(["--min-free-gb", bad, "--output-dir", str(self.directory)])
        self.assertEqual(update_database.free_gib("0"), 0.0)
        self.assertEqual(update_database.free_gib("50"), 50.0)

    def test_merge_budget_counts_the_backfilled_rows(self) -> None:
        (self.directory / "observations.parquet").write_bytes(b"x" * 1000)
        estimate = update_database.staged_bytes_estimate
        self.assertEqual(
            estimate(self.directory, observations=False, taxonomy=False, merge=True, extra_bytes=600),
            1250 + 600,
        )
        # A rebuild without backfill stages only the export; the merge is a hard link.
        self.assertEqual(estimate(self.directory, observations=True, taxonomy=False), 1250)
        self.assertEqual(
            estimate(self.directory, observations=True, taxonomy=False, merge=True, extra_bytes=600),
            1250 + 1250 + 600,
        )


class FakeInaturalist:
    """Serves HEAD versions and downloads for the two archive URLs."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.releases: dict[str, dict[str, object]] = {}
        self.files: dict[str, Path] = {}
        self.downloads: list[str] = []

    def publish(self, url: str, member: str, rows: list[list[str]], date: str) -> None:
        path = self.directory / f"{len(self.downloads)}-{date}-{member}.zip"
        write_zip(path, member, rows)
        self.files[url] = path
        self.releases[url] = {
            "last_modified": date,
            "etag": f'"{date}"',
            "size": path.stat().st_size,
        }

    def remote_version(self, url: str) -> dict[str, object]:
        return dict(self.releases[url])

    def download(self, url, destination, *, validator=None, min_free_bytes=0,
                 member=None, on_start=None):
        self.downloads.append(url)
        shutil.copyfile(self.files[url], destination)
        return dict(self.releases[url])


class UpdateRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory)
        self.output = self.directory / "srv"
        self.work = self.directory / "data"
        self.inat = FakeInaturalist(self.directory)
        self.inat.publish(update_database.OBSERVATIONS_URL, "observations.csv", OBSERVATION_ROWS, "Thu, 12 Nov 2026")
        self.inat.publish(update_database.TAXONOMY_URL, "taxa.csv", TAXONOMY_ROWS, "Sun, 01 Nov 2026")
        for target, replacement in (
            ("status", mock.DEFAULT),
            ("remote_version", self.inat.remote_version),
            ("download", self.inat.download),
        ):
            patcher = mock.patch.object(update_database, target, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.disk = mock.patch("update_database.shutil.disk_usage", return_value=PLENTY)
        self.disk.start()
        self.addCleanup(self.disk.stop)

    def run_update(self, *extra: str) -> tuple[int, str]:
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            code = update_database.main(
                ["--output-dir", str(self.output), "--work-dir", str(self.work), *extra]
            )
        return code, errors.getvalue()

    def mtime(self, name: str) -> int:
        return (self.output / name).stat().st_mtime_ns

    def test_rebuilds_only_what_inaturalist_republished(self) -> None:
        self.assertEqual(self.run_update(), (0, ""))
        self.assertEqual(len(self.inat.downloads), 2)
        state = json.loads((self.output / update_database.STATE_NAME).read_text())
        self.assertEqual(state["observations_source"]["last_modified"], "Thu, 12 Nov 2026")
        self.assertEqual(state["taxonomy_source"]["last_modified"], "Sun, 01 Nov 2026")
        # The archives went to the work directory and were removed after the build.
        self.assertEqual(list(self.work.iterdir()), [])

        observations_built = self.mtime(update_database.GBIF_BASE_NAME)
        taxonomy_built = self.mtime("taxonomy.parquet")
        self.assertEqual(self.run_update(), (0, ""))
        self.assertEqual(len(self.inat.downloads), 2, "nothing new was published")
        self.assertEqual(self.mtime(update_database.GBIF_BASE_NAME), observations_built)
        self.assertEqual(self.mtime("taxonomy.parquet"), taxonomy_built)

        self.inat.publish(update_database.TAXONOMY_URL, "taxa.csv", TAXONOMY_ROWS, "Tue, 01 Dec 2026")
        self.assertEqual(self.run_update(), (0, ""))
        self.assertEqual(self.inat.downloads[2:], [update_database.TAXONOMY_URL])
        self.assertEqual(self.mtime(update_database.GBIF_BASE_NAME), observations_built)
        self.assertNotEqual(self.mtime("taxonomy.parquet"), taxonomy_built)

    def test_state_from_last_modified_only_versions_is_honoured(self) -> None:
        self.assertEqual(self.run_update(), (0, ""))
        state_path = self.output / update_database.STATE_NAME
        state = json.loads(state_path.read_text())
        legacy = {
            "gbif_last_modified": state["observations_source"]["last_modified"],
            "taxonomy_source": state["taxonomy_source"],
        }
        state_path.write_text(json.dumps(legacy))

        self.assertEqual(self.run_update(), (0, ""))
        self.assertEqual(len(self.inat.downloads), 2)

    def test_legacy_observation_version_survives_a_taxonomy_only_rebuild(self) -> None:
        self.assertEqual(self.run_update(), (0, ""))
        state_path = self.output / update_database.STATE_NAME
        state = json.loads(state_path.read_text())
        # State as the old updater wrote it: no taxonomy_source at all.
        state_path.write_text(
            json.dumps({"gbif_last_modified": state["observations_source"]["last_modified"]})
        )

        self.assertEqual(self.run_update(), (0, ""))
        self.assertEqual(self.inat.downloads[2:], [update_database.TAXONOMY_URL])
        state = json.loads(state_path.read_text())
        self.assertNotIn("gbif_last_modified", state)
        self.assertEqual(state["observations_source"]["last_modified"], "Thu, 12 Nov 2026")

        self.assertEqual(self.run_update(), (0, ""))
        self.assertEqual(len(self.inat.downloads), 3, "the unchanged export is not fetched again")

    def test_legacy_archive_note_moves_beside_a_kept_archive(self) -> None:
        self.assertEqual(self.run_update(), (0, ""))
        kept = self.output / update_database.OBSERVATIONS_ARCHIVE_NAME
        kept.write_bytes(b"an archive the old updater kept")
        state_path = self.output / update_database.STATE_NAME
        state = json.loads(state_path.read_text())
        state["archive_last_modified"] = "Thu, 05 Nov 2026"
        state_path.write_text(json.dumps(state))
        self.inat.publish(update_database.TAXONOMY_URL, "taxa.csv", TAXONOMY_ROWS, "Tue, 01 Dec 2026")

        self.assertEqual(self.run_update(), (0, ""))
        self.assertNotIn("archive_last_modified", json.loads(state_path.read_text()))
        self.assertEqual(
            update_database.read_json(update_database.version_path(kept)),
            {"last_modified": "Thu, 05 Nov 2026"},
        )

    def test_legacy_note_is_not_given_to_a_replacement_archive(self) -> None:
        # The old layout: archive kept in the output directory, its release
        # (5 Nov) only in the state. iNaturalist now publishes 12 Nov, and the
        # GET that fetches it carries no Last-Modified.
        self.output.mkdir()
        kept = self.output / update_database.OBSERVATIONS_ARCHIVE_NAME
        kept.write_bytes(b"an archive the old updater kept")
        (self.output / update_database.STATE_NAME).write_text(
            json.dumps({"archive_last_modified": "Thu, 05 Nov 2026"})
        )

        def anonymous(url, destination, *, on_start=None, **options):
            delivered = {
                **self.inat.remote_version(url), "last_modified": None, "etag": None
            }
            on_start(delivered)
            self.inat.download(url, destination, **options)
            return delivered

        errors = io.StringIO()
        with mock.patch.object(update_database, "download", anonymous), \
                contextlib.redirect_stderr(errors):
            code = update_database.main(
                ["--output-dir", str(self.output), "--keep-archives"]
            )
        self.assertEqual((code, errors.getvalue()), (0, ""))
        self.assertEqual(len(self.inat.downloads), 2, "the old archive was replaced")
        self.assertNotEqual(
            update_database.read_json(update_database.version_path(kept)),
            {"last_modified": "Thu, 05 Nov 2026"},
            "the new download must not be labelled with the old release",
        )

    def test_backfill_merge_needs_free_space_even_without_a_rebuild(self) -> None:
        self.assertEqual(self.run_update(), (0, ""))
        backfill = self.output / "backfill"
        backfill.mkdir()
        (backfill / "extra.parquet").touch()
        installed = self.mtime("observations.parquet")

        self.disk.stop()
        tight = DiskUsage(10**12, 10**12 - 5 * 1024**3, 5 * 1024**3)
        with mock.patch("update_database.shutil.disk_usage", return_value=tight):
            code, errors = self.run_update()
        self.disk.start()

        self.assertEqual(code, 1)
        self.assertIn("Not starting", errors)
        self.assertEqual(len(self.inat.downloads), 2, "nothing was republished")
        self.assertEqual(self.mtime("observations.parquet"), installed)

    def test_archive_from_a_failed_build_is_reused_not_downloaded_again(self) -> None:
        with mock.patch.object(
            update_database,
            "update_databases",
            side_effect=update_database.UpdateError("build failed"),
        ):
            code, errors = self.run_update()
        self.assertEqual(code, 1)
        self.assertIn("build failed", errors)
        self.assertTrue((self.work / update_database.OBSERVATIONS_ARCHIVE_NAME).exists())

        self.assertEqual(self.run_update(), (0, ""))
        self.assertEqual(len(self.inat.downloads), 2, "the kept archives were reused")

    def test_refuses_to_start_without_enough_free_space(self) -> None:
        self.disk.stop()
        tight = DiskUsage(10**12, 10**12 - 20 * 1024**3, 20 * 1024**3)
        with mock.patch("update_database.shutil.disk_usage", return_value=tight):
            code, errors = self.run_update("--min-free-gb", "50")
        self.disk.start()

        self.assertEqual(code, 1)
        self.assertIn("Not starting", errors)
        self.assertIn("must leave 50.0 GiB free", errors)
        self.assertEqual(self.inat.downloads, [])
        self.assertEqual(list(self.work.iterdir()), [], "a refused run leaves nothing behind")
        self.assertFalse((self.output / "observations.parquet").exists())


    def test_space_is_checked_again_after_a_download_of_unknown_size(self) -> None:
        self.inat.releases[update_database.OBSERVATIONS_URL]["size"] = None
        self.disk.stop()
        tight = DiskUsage(10**12, 10**12 - 30 * 1024**3, 30 * 1024**3)

        def disk_usage(path):
            # Plenty before the download; then the archive has used it up.
            return tight if self.inat.downloads else PLENTY

        with mock.patch("update_database.shutil.disk_usage", side_effect=disk_usage):
            code, errors = self.run_update("--min-free-gb", "50")
        self.disk.start()

        self.assertEqual(code, 1)
        self.assertIn("Not building", errors)
        self.assertIn("kept for the next run", errors)
        self.assertTrue((self.work / update_database.OBSERVATIONS_ARCHIVE_NAME).exists())
        self.assertFalse((self.output / "observations.parquet").exists())


class ArchiveVersionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory)
        patcher = mock.patch.object(update_database, "status")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.archive = self.directory / update_database.OBSERVATIONS_ARCHIVE_NAME
        self.part = self.directory / (self.archive.name + ".part")
        self.old = {"last_modified": "Thu, 05 Nov 2026", "etag": '"a"', "size": 1000}
        self.new = {"last_modified": "Thu, 12 Nov 2026", "etag": '"b"', "size": 1200}

    def test_partial_download_of_an_older_release_is_discarded(self) -> None:
        self.part.write_bytes(b"x" * 400)
        update_database.write_json(update_database.version_path(self.archive), self.old)

        self.assertEqual(update_database.prepare_archive(self.archive, self.new), 1200)
        self.assertFalse(self.part.exists())

    def test_partial_download_of_the_current_release_resumes(self) -> None:
        self.part.write_bytes(b"x" * 400)
        update_database.write_json(update_database.version_path(self.archive), self.new)

        self.assertEqual(update_database.prepare_archive(self.archive, self.new), 800)
        self.assertTrue(self.part.exists())

    def test_archive_fetched_separately_is_adopted_when_its_size_matches(self) -> None:
        self.archive.write_bytes(b"x" * 1200)
        self.assertEqual(update_database.prepare_archive(self.archive, self.new), 0)
        self.assertTrue(self.archive.exists())

        self.archive.write_bytes(b"x" * 999)
        update_database.version_path(self.archive).unlink()
        self.assertEqual(update_database.prepare_archive(self.archive, self.new), 1200)
        self.assertFalse(self.archive.exists())

    def test_short_archive_of_the_current_release_resumes_instead_of_being_reused(self) -> None:
        self.archive.write_bytes(b"x" * 700)
        update_database.write_json(update_database.version_path(self.archive), self.new)

        self.assertEqual(update_database.prepare_archive(self.archive, self.new), 500)
        self.assertFalse(self.archive.exists())
        self.assertEqual(self.part.stat().st_size, 700)

    def test_legacy_state_note_stops_an_old_archive_being_adopted_by_size(self) -> None:
        self.archive.write_bytes(b"x" * 1200)  # same size as the new release
        legacy = {"last_modified": self.old["last_modified"]}
        self.assertEqual(update_database.prepare_archive(self.archive, self.new, legacy), 1200)
        self.assertFalse(self.archive.exists())

    def test_unknown_size_reuses_only_a_complete_zip(self) -> None:
        unknown = {**self.new, "size": None}
        update_database.write_json(update_database.version_path(self.archive), unknown)
        self.archive.write_bytes(b"PK\x03\x04 cut short")
        self.assertIsNone(update_database.prepare_archive(self.archive, unknown))
        self.assertFalse(self.archive.exists())

        write_zip(self.archive, "taxa.csv", TAXONOMY_ROWS)
        update_database.write_json(update_database.version_path(self.archive), unknown)
        self.assertIsNone(
            update_database.prepare_archive(self.archive, unknown, member="observations.csv"),
            "a ZIP without the CSV is not reused",
        )
        self.assertFalse(self.archive.exists())

        write_zip(self.archive, "observations.csv", OBSERVATION_ROWS)
        update_database.write_json(update_database.version_path(self.archive), unknown)
        self.assertEqual(
            update_database.prepare_archive(self.archive, unknown, member="observations.csv"), 0
        )

    def fake_download(self, delivered, *, fail=False):
        def download(url, destination, *, validator=None, min_free_bytes=0,
                     member=None, on_start=None):
            on_start(delivered)
            self.part.write_bytes(b"x" * 300)
            if fail:
                raise update_database.UpdateError("connection reset")
            os.replace(self.part, destination)
            return delivered
        return mock.patch.object(update_database, "download", download)

    def test_release_delivered_by_the_download_is_recorded(self) -> None:
        with self.fake_download(dict(self.new)):
            got = update_database.ensure_archive(self.archive, "https://example.org/a.zip", self.old)
        self.assertEqual(got, self.new)
        self.assertEqual(update_database.read_json(update_database.version_path(self.archive)), self.new)

        self.archive.unlink()
        anonymous = {"last_modified": None, "etag": None, "size": 1200}
        with self.fake_download(anonymous):
            got = update_database.ensure_archive(self.archive, "https://example.org/a.zip", self.old)
        self.assertIsNone(got, "the GET could not confirm which release it was")
        self.assertFalse(update_database.version_path(self.archive).exists())

    def test_interrupted_download_of_a_newer_release_is_not_resumed_as_the_old_one(self) -> None:
        # HEAD said old; the GET delivered new and was cut off.
        with self.fake_download(dict(self.new), fail=True):
            with self.assertRaises(update_database.UpdateError):
                update_database.ensure_archive(self.archive, "https://example.org/a.zip", self.old)
        self.assertTrue(self.part.exists())
        self.assertEqual(update_database.read_json(update_database.version_path(self.archive)), self.new)
        # The old release is published again: the partial (new bytes) must go.
        self.assertEqual(update_database.prepare_archive(self.archive, self.old), 1000)
        self.assertFalse(self.part.exists())

    def test_same_release_needs_matching_last_modified_and_known_fields(self) -> None:
        self.assertTrue(update_database.same_release(dict(self.new), self.new))
        self.assertTrue(
            update_database.same_release({"last_modified": "Thu, 12 Nov 2026"}, self.new)
        )
        self.assertFalse(update_database.same_release({**self.new, "size": 1}, self.new))
        self.assertFalse(update_database.same_release(self.old, self.new))
        self.assertFalse(update_database.same_release(None, self.new))
        self.assertFalse(
            update_database.same_release(self.new, {**self.new, "last_modified": None})
        )


class FakeResponse:
    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.status = status
        self.headers = headers
        self._body = io.BytesIO(body)

    def read(self, size: int = -1) -> bytes:
        return self._body.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


class DownloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory)
        for target, value in (("status", mock.DEFAULT), ("COPY_BUFFER_BYTES", 10),
                              ("SPACE_CHECK_INTERVAL_BYTES", 20)):
            patcher = mock.patch.object(update_database, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.destination = self.directory / "archive.zip"
        self.part = self.directory / "archive.zip.part"
        self.requests: list = []

    def respond(self, response: FakeResponse):
        def urlopen(request, timeout):
            self.requests.append(request)
            return response
        return mock.patch("update_database.urllib.request.urlopen", urlopen)

    def test_download_stops_when_free_space_runs_low(self) -> None:
        body = b"0123456789" * 10
        roomy = DiskUsage(1000, 0, 1000)
        low = DiskUsage(1000, 990, 10)
        with self.respond(FakeResponse(200, {"Content-Length": "100"}, body)), \
                mock.patch("update_database.shutil.disk_usage", side_effect=[roomy, low]):
            with self.assertRaisesRegex(update_database.UpdateError, "Stopped downloading"):
                update_database.download(
                    "https://example.org/a.zip", self.destination, min_free_bytes=50
                )
        self.assertFalse(self.destination.exists())
        self.assertEqual(self.part.read_bytes(), body[:20], "kept for resuming")

    def test_download_stops_before_a_stretch_that_would_cross_the_reserve(self) -> None:
        # 60 free, 50 reserved: the next 20-byte stretch plus a chunk would cross it.
        with self.respond(FakeResponse(200, {"Content-Length": "100"}, b"x" * 100)), \
                mock.patch("update_database.shutil.disk_usage",
                           return_value=DiskUsage(1000, 940, 60)):
            with self.assertRaisesRegex(update_database.UpdateError, "Stopped downloading"):
                update_database.download(
                    "https://example.org/a.zip", self.destination, min_free_bytes=50
                )
        self.assertEqual(self.part.read_bytes(), b"")

    def test_unknown_length_download_must_be_a_complete_zip(self) -> None:
        with self.respond(FakeResponse(200, {}, b"PK\x03\x04 cut short")):
            with self.assertRaisesRegex(update_database.UpdateError, "without a complete ZIP"):
                update_database.download("https://example.org/a.zip", self.destination)
        self.assertFalse(self.destination.exists())
        self.assertTrue(self.part.exists())

    def corrupt_central_directory(self, path: Path) -> bytes:
        data = bytearray(path.read_bytes())
        at = data.rfind(b"PK\x01\x02")  # central directory file header
        data[at:at + 4] = b"XXXX"  # bad signature; the end record still points here
        return bytes(data)

    def test_unknown_length_download_needs_a_readable_zip_with_the_csv(self) -> None:
        source = self.directory / "source.zip"
        write_zip(source, "observations.csv", OBSERVATION_ROWS)
        damaged = self.corrupt_central_directory(source)
        self.assertTrue(zipfile.is_zipfile(io.BytesIO(damaged)), "is_zipfile alone accepts it")
        write_zip(source, "taxa.csv", TAXONOMY_ROWS)
        wrong_member = source.read_bytes()
        for label, body in (("corrupt central directory", damaged), ("missing member", wrong_member)):
            with self.subTest(label):
                self.part.unlink(missing_ok=True)
                self.destination.unlink(missing_ok=True)
                with self.respond(FakeResponse(200, {}, body)):
                    with self.assertRaisesRegex(update_database.UpdateError, "without a complete ZIP"):
                        update_database.download(
                            "https://example.org/a.zip", self.destination, member="observations.csv"
                        )
                self.assertFalse(self.destination.exists())

    def test_old_partial_is_emptied_before_the_new_release_is_noted(self) -> None:
        self.part.write_bytes(b"bytes of release A")
        seen = []

        def on_start(identity):
            seen.append(self.part.read_bytes())
            raise update_database.UpdateError("stopped right after noting")

        headers = {"Content-Length": "8", "Last-Modified": "B", "ETag": '"b"'}
        with self.respond(FakeResponse(200, headers, b"B's file")):
            with self.assertRaises(update_database.UpdateError):
                update_database.download(
                    "https://example.org/a.zip", self.destination, validator='"a"',
                    on_start=on_start,
                )
        self.assertEqual(seen, [b""], "no A bytes remain when B is noted")

    def test_full_download_reports_the_release_it_delivered(self) -> None:
        headers = {"Content-Length": "8", "Last-Modified": "Sat, 05 Dec 2026", "ETag": '"b"'}
        with self.respond(FakeResponse(200, headers, b"new file")):
            got = update_database.download("https://example.org/a.zip", self.destination)
        self.assertEqual(got, {"last_modified": "Sat, 05 Dec 2026", "etag": '"b"', "size": 8})

    def test_connection_closed_early_keeps_a_resumable_partial(self) -> None:
        body = b"0123456789" * 5
        with self.respond(FakeResponse(200, {"Content-Length": "100"}, body)):
            with self.assertRaisesRegex(update_database.UpdateError, "ended at"):
                update_database.download("https://example.org/a.zip", self.destination)
        self.assertFalse(self.destination.exists(), "never installed as complete")
        self.assertEqual(self.part.read_bytes(), body)

    def test_resume_asks_for_the_rest_only_if_the_file_is_unchanged(self) -> None:
        self.part.write_bytes(b"0123456789")
        response = FakeResponse(206, {"Content-Range": "bytes 10-19/20"}, b"abcdefghij")
        with self.respond(response):
            update_database.download(
                "https://example.org/a.zip", self.destination, validator='"etag-1"'
            )
        sent = {name.lower(): value for name, value in self.requests[0].header_items()}
        self.assertEqual(sent["range"], "bytes=10-")
        self.assertEqual(sent["if-range"], '"etag-1"')
        self.assertEqual(self.destination.read_bytes(), b"0123456789abcdefghij")

    def test_changed_file_during_resume_is_downloaded_whole(self) -> None:
        self.part.write_bytes(b"stale bytes")
        with self.respond(FakeResponse(200, {"Content-Length": "8"}, b"new file")):
            update_database.download(
                "https://example.org/a.zip", self.destination, validator='"etag-2"'
            )
        self.assertEqual(self.destination.read_bytes(), b"new file")


if __name__ == "__main__":
    unittest.main()
