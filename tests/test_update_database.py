import contextlib
import csv
import io
import json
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

    def download(self, url, destination, *, validator=None, min_free_bytes=0) -> None:
        self.downloads.append(url)
        shutil.copyfile(self.files[url], destination)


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
        low = DiskUsage(1000, 990, 10)
        with self.respond(FakeResponse(200, {"Content-Length": "100"}, body)), \
                mock.patch("update_database.shutil.disk_usage", return_value=low):
            with self.assertRaisesRegex(update_database.UpdateError, "Stopped downloading"):
                update_database.download(
                    "https://example.org/a.zip", self.destination, min_free_bytes=50
                )
        self.assertFalse(self.destination.exists())
        self.assertEqual(self.part.read_bytes(), body[:20], "kept for resuming")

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
