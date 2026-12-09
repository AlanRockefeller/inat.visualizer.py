#!/usr/bin/env python3
"""Rebuild the visualizer's local Parquet databases from iNaturalist DWCA files.

One command keeps everything current:

    python update_database.py [--upload dikarya.us]

1. If iNaturalist has published a new GBIF export since the last build (or
   there is no build yet), download it and rebuild observations-gbif.parquet.
   The taxonomy archive is checked the same way and rebuilt only when it
   changed. Nothing is downloaded when iNaturalist has not published a new
   file, and a download interrupted or kept from a failed build is reused.
2. If a backfill store exists (see backfill_observations.py), fetch the
   observations the export leaves out, up to today's API budget.
3. Merge the two into observations.parquet, the export winning for any
   observation in both.
4. With --upload, copy the databases to the server and swap them in.

The CSVs are read straight out of the ZIP archives, never extracted, so a
rebuild needs room for the archives (about 30 GB) rather than the 100+ GB of
CSV inside them. Archives and DuckDB's temporary files go in --work-dir. The
update does not start, and stops downloading, if that filesystem would be left
with less than --min-free-gb free.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.csv as pa_csv


OBSERVATIONS_URL = (
    "https://static.inaturalist.org/observations/gbif-observations-dwca.zip"
)
TAXONOMY_URL = "https://www.inaturalist.org/taxa/inaturalist-taxonomy.dwca.zip"
OBSERVATIONS_ARCHIVE_NAME = "gbif-observations-dwca.zip"
TAXONOMY_ARCHIVE_NAME = "inaturalist-taxonomy.dwca.zip"
GBIF_BASE_NAME = "observations-gbif.parquet"
STATE_NAME = "update_state.json"
# Parquet footer key telling the web app which licenses the database covers:
# 'all' once backfilled rows are merged in; absent for the export alone.
LICENSES_KEY = "inat_licenses"
USER_AGENT = "iNat-Seasonal-Visualizer-database-updater/1"
OBSERVATION_COLUMNS = (
    "id",
    "decimalLatitude",
    "decimalLongitude",
    "taxonID",
    "taxonRank",
    "eventDate",
)
TAXONOMY_COLUMNS = ("taxonID", "parentNameUsageID")
# Free space a run leaves on the work directory's filesystem unless
# --min-free-gb says otherwise.
DEFAULT_MIN_FREE_GB = 10.0
# DuckDB may spill this much into the work directory while building or merging;
# the free-space check sets it aside.
DUCKDB_TEMP_LIMIT_BYTES = 10 * 1024**3
# Kept free beside the installed databases while new ones are staged there.
OUTPUT_RESERVE_BYTES = 2 * 1024**3
# A download re-checks free space after this many bytes.
SPACE_CHECK_INTERVAL_BYTES = 1024**3
# How often the CSV stream reports progress.
PROGRESS_INTERVAL_SECONDS = 30.0
COPY_BUFFER_BYTES = 16 * 1024**2


class UpdateError(RuntimeError):
    """Raised when an input cannot safely produce a replacement database."""


def status(message: str) -> None:
    """Print an immediately visible status message."""
    print(message, flush=True)


def human_size(size: int | None) -> str:
    """Return a compact binary size for progress messages."""
    if size is None:
        return "unknown size"
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def sql_literal(value: str | Path) -> str:
    """Quote a string for a DuckDB SQL statement."""
    return "'" + str(value).replace("'", "''") + "'"


def _content_range_total(header: str | None) -> int | None:
    if not header or "/" not in header:
        return None
    total = header.rsplit("/", 1)[1]
    return int(total) if total.isdigit() else None


def download(
    url: str,
    destination: Path,
    *,
    validator: str | None = None,
    min_free_bytes: int = 0,
    member: str | None = None,
    on_start: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object] | None:
    """Download *url* with a resumable .part file, then rename it atomically.

    *validator* (an ETag or Last-Modified value) is sent as If-Range when
    resuming, so a file that changed since the partial download began comes
    back whole instead of being spliced onto the old bytes. Before each
    SPACE_CHECK_INTERVAL_BYTES stretch the download stops, keeping the partial
    file for next time, unless that stretch fits above *min_free_bytes*.

    Returns the identity (Last-Modified, ETag, size) of the file a full GET
    delivered, or None when the bytes were resumed. *on_start* receives that
    identity before any byte is written, so the caller can note which release
    a kept partial belongs to. When the response gives no length, the file is
    installed only if it opens as a ZIP holding *member*.
    """
    part = destination.with_name(destination.name + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if existing:
        headers["Range"] = f"bytes={existing}-"
        if validator:
            headers["If-Range"] = validator
        status(f"Resuming {destination.name} at {human_size(existing)}...")
    else:
        status(f"Downloading {destination.name}...")

    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as error:
        total = _content_range_total(error.headers.get("Content-Range"))
        if error.code == 416 and total == existing:
            os.replace(part, destination)
            return None
        raise UpdateError(f"Download failed for {url}: {error}") from error
    except OSError as error:
        raise UpdateError(f"Download failed for {url}: {error}") from error

    with response:
        resumed = response.status == 206
        if resumed:
            mode = "ab"
            downloaded = existing
            total = _content_range_total(response.headers.get("Content-Range"))
        else:
            mode = "wb"
            downloaded = 0
            length = response.headers.get("Content-Length")
            total = int(length) if length and length.isdigit() else None
        identity = None
        if not resumed:
            identity = {
                "last_modified": response.headers.get("Last-Modified"),
                "etag": response.headers.get("ETag"),
                "size": total,
            }

        last_report = 0.0
        since_space_check = SPACE_CHECK_INTERVAL_BYTES  # check before the first write
        with part.open(mode) as output:
            # "wb" has emptied any older partial by now, so the new release is
            # never noted beside bytes of a different one.
            if identity is not None and on_start is not None:
                on_start(identity)
            while chunk := response.read(COPY_BUFFER_BYTES):
                if min_free_bytes and since_space_check >= SPACE_CHECK_INTERVAL_BYTES:
                    since_space_check = 0
                    free = shutil.disk_usage(part.parent).free
                    # Room for everything written before the next check.
                    if free - SPACE_CHECK_INTERVAL_BYTES - len(chunk) < min_free_bytes:
                        raise UpdateError(
                            f"Stopped downloading {destination.name}: {part.parent} "
                            f"is down to {human_size(free)} free, below the "
                            f"{human_size(min_free_bytes)} this update must leave. "
                            "The partial download is kept and resumes next time."
                        )
                output.write(chunk)
                downloaded += len(chunk)
                since_space_check += len(chunk)
                now = time.monotonic()
                if now - last_report >= 2:
                    if total:
                        percent = 100 * downloaded / total
                        status(
                            f"  {destination.name}: {percent:5.1f}% "
                            f"({human_size(downloaded)} / {human_size(total)})"
                        )
                    else:
                        status(f"  {destination.name}: {human_size(downloaded)}")
                    last_report = now

    if total is not None and downloaded != total:
        raise UpdateError(
            f"Download of {destination.name} ended at {human_size(downloaded)} of "
            f"{human_size(total)}. The partial download is kept and resumes next time."
        )
    if total is None and not archive_holds(part, member):
        # No length to check against: a ZIP whose central directory is missing
        # or damaged, or that lacks the CSV, was cut short or is not the export.
        raise UpdateError(
            f"Download of {destination.name} ended at {human_size(downloaded)} without "
            "a complete ZIP. The partial download is kept and resumes next time."
        )
    os.replace(part, destination)
    status(f"Downloaded {destination.name} ({human_size(destination.stat().st_size)}).")
    return identity


def ensure_archive(
    path: Path,
    url: str,
    version: dict[str, object] | None = None,
    *,
    min_free_bytes: int = 0,
    member: str | None = None,
) -> dict[str, object] | None:
    """Download an archive unless it is already here; return its release.

    Call prepare_archive() first: it removes copies of an older release, so an
    archive still present here is the one to build from. If iNaturalist
    replaced the file between the HEAD request and the download, the release
    the GET delivered is noted instead, before any byte of it is kept, or the
    note is removed if the GET does not say (an unnoted partial is discarded
    next time rather than resumed).
    """
    if path.exists():
        status(f"Using existing archive {path} ({human_size(path.stat().st_size)}).")
        return version
    path.parent.mkdir(parents=True, exist_ok=True)
    if version:
        # Note the release first, so a partial download is resumed only for it.
        write_json(version_path(path), version)

    def bind(delivered: dict[str, object]) -> None:
        nonlocal version
        if same_release(version, delivered):
            return
        if delivered.get("last_modified"):
            status(f"{path.name} changed since it was checked; noting the release being downloaded.")
            version = delivered
            write_json(version_path(path), version)
        else:
            version = None
            version_path(path).unlink(missing_ok=True)

    download(
        url,
        path,
        validator=range_validator(version) if version else None,
        min_free_bytes=min_free_bytes,
        member=member,
        on_start=bind,
    )
    return version


def remote_version(url: str) -> dict[str, object]:
    """Identify the file published at *url* by its Last-Modified, ETag and size."""
    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            headers = response.headers
    except OSError as error:
        raise UpdateError(f"Could not check {url}: {error}") from error
    length = headers.get("Content-Length") or ""
    return {
        "last_modified": headers.get("Last-Modified"),
        "etag": headers.get("ETag"),
        "size": int(length) if length.isdigit() else None,
    }


def same_release(
    recorded: dict[str, object] | None, remote: dict[str, object] | None
) -> bool:
    """Whether *recorded* describes the file iNaturalist publishes now.

    Last-Modified must match. ETag and size must match too when both records
    have them (state written by older versions holds only Last-Modified).
    """
    if not recorded or not remote or not remote.get("last_modified"):
        return False
    if recorded.get("last_modified") != remote["last_modified"]:
        return False
    return all(
        recorded.get(key) == remote.get(key)
        for key in ("etag", "size")
        if recorded.get(key) is not None and remote.get(key) is not None
    )


def range_validator(version: dict[str, object]) -> str | None:
    """The If-Range value for *version*: a strong ETag, else Last-Modified."""
    etag = version.get("etag")
    if isinstance(etag, str) and etag and not etag.startswith("W/"):
        return etag
    last_modified = version.get("last_modified")
    return last_modified if isinstance(last_modified, str) else None


def version_path(archive: Path) -> Path:
    """Where the release an archive (or its .part) was downloaded from is noted."""
    return archive.with_name(archive.name + ".version.json")


def read_json(path: Path) -> dict[str, object] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def write_json(path: Path, value: dict[str, object]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def prepare_archive(
    archive: Path,
    remote: dict[str, object],
    legacy: dict[str, object] | None = None,
    member: str | None = None,
) -> int | None:
    """Keep only local copies of the current release; return bytes left to fetch.

    A complete archive from this release (an earlier run that failed after
    downloading, or --keep-archives) is reused. So is a partial download, which
    resumes. Copies of an older release are deleted. A complete archive with no
    note of its release (fetched separately, e.g. with wget) is adopted if its
    size matches the published file, unless *legacy* (the release an older
    updater recorded in its state) identifies it. Returns None when the size is
    unknown.
    """
    note = version_path(archive)
    part = archive.with_name(archive.name + ".part")
    recorded = read_json(note) or legacy
    size = remote.get("size")
    if archive.exists():
        have = archive.stat().st_size
        if same_release(recorded, remote) and (
            have == size if isinstance(size, int) else archive_holds(archive, member)
        ):
            status(f"Reusing {archive.name}, already downloaded from this release.")
            return 0
        if same_release(recorded, remote) and isinstance(size, int) and have < size:
            # Cut short (e.g. by an older updater that did not check length).
            status(f"Resuming {archive.name}: it is shorter than the published file.")
            os.replace(archive, part)
            return size - have
        if recorded is None and archive.stat().st_size == remote.get("size"):
            status(f"Using {archive.name} found in {archive.parent}: it matches the published size.")
            write_json(note, remote)
            return 0
        status(f"Removing {archive.name}: it is not a copy of the current release.")
        archive.unlink()
    if part.exists() and not same_release(recorded, remote):
        status(f"Discarding a partial download of an older {archive.name}.")
        part.unlink()
    if not isinstance(size, int):
        return None
    return max(size - (part.stat().st_size if part.exists() else 0), 0)


def local_archive_version(archive: Path, url: str) -> dict[str, object] | None:
    """The release an archive named on the command line came from, if known."""
    recorded = read_json(version_path(archive))
    if recorded is not None:
        return recorded
    try:
        remote = remote_version(url)
    except UpdateError:
        return None
    # A copy of the current release has its exact size.
    return remote if archive.stat().st_size == remote.get("size") else None


def archive_holds(path: Path, member: str | None) -> bool:
    """Whether *path* is a ZIP whose central directory reads and lists *member*."""
    try:
        with zipfile.ZipFile(path) as archive:
            if member is not None:
                find_member(archive, member)
    except (OSError, zipfile.BadZipFile, UpdateError):
        return False
    return True


def find_member(archive: zipfile.ZipFile, basename: str) -> zipfile.ZipInfo:
    """Find one archive member by basename without trusting its directory path."""
    matches = [
        info
        for info in archive.infolist()
        if not info.is_dir() and Path(info.filename).name == basename
    ]
    if len(matches) != 1:
        raise UpdateError(
            f"Expected exactly one {basename!r} in {archive.filename}, "
            f"found {len(matches)}."
        )
    return matches[0]


@contextlib.contextmanager
def open_member(
    archive_path: Path, basename: str
) -> Iterator[tuple[zipfile.ZipInfo, zipfile.ZipExtFile]]:
    """Open one member of a DwC-A ZIP as a stream, without extracting it.

    zipfile checks the member's CRC when the stream reaches its end and raises
    BadZipFile on a mismatch, so a damaged archive fails instead of yielding
    fewer rows.
    """
    try:
        archive = zipfile.ZipFile(archive_path)
    except (OSError, zipfile.BadZipFile) as error:
        raise UpdateError(
            f"{archive_path} is not a complete ZIP archive. If it is still "
            "downloading, wait for that download to finish and run this again."
        ) from error
    with archive:
        member = find_member(archive, basename)
        try:
            stream = archive.open(member)
        except (OSError, zipfile.BadZipFile) as error:
            raise UpdateError(
                f"Could not open {basename} in {archive_path.name}: {error}"
            ) from error
        with stream:
            yield member, stream


def require_member_columns(
    archive_path: Path, basename: str, required: set[str]
) -> None:
    """Check a zipped CSV's header before beginning an expensive conversion."""
    with open_member(archive_path, basename) as (_, stream):
        try:
            header = stream.readline().decode("utf-8-sig")
            columns = next(csv.reader([header]))
        except (OSError, UnicodeError, StopIteration, csv.Error, zipfile.BadZipFile) as error:
            raise UpdateError(
                f"Could not read the header of {basename} in {archive_path.name}: {error}"
            ) from error
    missing = sorted(required.difference(columns))
    if missing:
        raise UpdateError(
            f"{basename} in {archive_path.name} is missing required columns: "
            f"{', '.join(missing)}"
        )


# What a damaged archive raises while its member is streamed.
STREAM_ERRORS = (pa.ArrowException, zipfile.BadZipFile, zlib.error, EOFError)


class _ProgressStream:
    """A read-only file wrapper that reports how far a long stream has got."""

    def __init__(self, stream: zipfile.ZipExtFile, label: str, total: int) -> None:
        self._stream = stream
        self._label = label
        self._total = total
        self._done = 0
        self._last_report = time.monotonic()
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        data = self._stream.read(size)
        self._done += len(data)
        now = time.monotonic()
        if now - self._last_report >= PROGRESS_INTERVAL_SECONDS:
            self._last_report = now
            percent = 100 * self._done / self._total if self._total else 0.0
            status(
                f"  {self._label}: {percent:5.1f}% "
                f"({human_size(self._done)} / {human_size(self._total)})"
            )
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def tell(self) -> int:
        return self._done

    def close(self) -> None:
        self.closed = True


@contextlib.contextmanager
def zipped_csv_view(
    connection: duckdb.DuckDBPyConnection,
    archive_path: Path,
    basename: str,
    columns: tuple[str, ...],
    view_name: str,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Expose *columns* of a zipped CSV as *view_name* on a cursor it yields.

    pyarrow parses the CSV incrementally as it is decompressed, so nothing is
    written to disk. All values arrive as text, and empty fields as NULL, as
    with DuckDB's own read_csv(all_varchar = true). The view can be scanned
    once. It lives on its own cursor because DuckDB will not register a view on
    a connection that still holds an unfinished result.
    """
    require_member_columns(archive_path, basename, set(columns))
    with open_member(archive_path, basename) as (member, stream):
        status(
            f"Reading {basename} ({human_size(member.file_size)}) straight from "
            f"{archive_path.name}..."
        )
        try:
            reader = pa_csv.open_csv(
                _ProgressStream(stream, basename, member.file_size),
                read_options=pa_csv.ReadOptions(block_size=COPY_BUFFER_BYTES),
                parse_options=pa_csv.ParseOptions(
                    delimiter=",",
                    quote_char='"',
                    double_quote=True,
                    newlines_in_values=True,
                ),
                convert_options=pa_csv.ConvertOptions(
                    include_columns=list(columns),
                    column_types={name: pa.string() for name in columns},
                    null_values=[""],
                    strings_can_be_null=True,
                    quoted_strings_can_be_null=True,
                ),
            )
        except STREAM_ERRORS as error:
            raise UpdateError(f"Could not read {basename} in {archive_path.name}: {error}") from error
        cursor = connection.cursor()
        try:
            cursor.register(view_name, reader)
            yield cursor
        except STREAM_ERRORS as error:
            raise UpdateError(f"Could not read {basename} in {archive_path.name}: {error}") from error
        finally:
            cursor.close()


def configure_duckdb(temp_directory: Path) -> duckdb.DuckDBPyConnection:
    """Create a conversion connection that may spill, up to a cap, into *temp_directory*."""
    duckdb_temp = temp_directory / "duckdb-temp"
    duckdb_temp.mkdir()
    connection = duckdb.connect(
        database=":memory:",
        config={
            "temp_directory": str(duckdb_temp),
            "max_temp_directory_size": f"{DUCKDB_TEMP_LIMIT_BYTES // 1024**3}GiB",
        },
    )
    connection.execute("SET preserve_insertion_order = false")
    connection.execute("PRAGMA enable_progress_bar")
    connection.execute("PRAGMA progress_bar_time = 2000")
    return connection


def build_observations_parquet(
    connection: duckdb.DuckDBPyConnection, archive_path: Path, output_path: Path
) -> None:
    """Keep only the fields used by visualizer.py and reject unusable records."""
    output = sql_literal(output_path)
    with zipped_csv_view(
        connection, archive_path, "observations.csv", OBSERVATION_COLUMNS, "observation_rows"
    ) as cursor:
        status("Building observations.parquet with DuckDB (this is the long step)...")
        cursor.execute(
            f"""
            COPY (
                WITH parsed AS (
                    SELECT
                        TRY_CAST(id AS BIGINT) AS id,
                        TRY_CAST(
                            ROUND(TRY_CAST(decimalLatitude AS DOUBLE), 3)
                            AS DECIMAL(8, 3)
                        ) AS decimalLatitude,
                        TRY_CAST(
                            ROUND(TRY_CAST(decimalLongitude AS DOUBLE), 3)
                            AS DECIMAL(8, 3)
                        ) AS decimalLongitude,
                        TRY_CAST(taxonID AS BIGINT) AS taxonID,
                        taxonRank,
                        TRY_CAST(eventDate AS DATE) AS eventDate
                    FROM observation_rows
                )
                SELECT *
                FROM parsed
                WHERE id IS NOT NULL
                  AND decimalLatitude BETWEEN -90 AND 90
                  AND decimalLongitude BETWEEN -180 AND 180
                  AND taxonID IS NOT NULL
                  AND eventDate IS NOT NULL
            ) TO {output} (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                ROW_GROUP_SIZE 1000000
            )
            """
        )


def build_taxonomy_parquet(
    connection: duckdb.DuckDBPyConnection, archive_path: Path, output_path: Path
) -> None:
    """Build the id/parent_id hierarchy consumed by the recursive app query."""
    output = sql_literal(output_path)
    with zipped_csv_view(
        connection, archive_path, "taxa.csv", TAXONOMY_COLUMNS, "taxon_rows"
    ) as cursor:
        status("Building taxonomy.parquet...")
        cursor.execute(
            f"""
            COPY (
                WITH parsed AS (
                    SELECT
                        TRY_CAST(
                            REGEXP_EXTRACT(taxonID, '([0-9]+)/*$', 1) AS INTEGER
                        ) AS id,
                        TRY_CAST(
                            REGEXP_EXTRACT(parentNameUsageID, '([0-9]+)/*$', 1)
                            AS INTEGER
                        ) AS parent_id
                    FROM taxon_rows
                )
                SELECT id, parent_id
                FROM parsed
                WHERE id IS NOT NULL
            ) TO {output} (
                FORMAT PARQUET,
                COMPRESSION ZSTD,
                ROW_GROUP_SIZE 1000000
            )
            """
        )


def parquet_schema(
    connection: duckdb.DuckDBPyConnection, path: Path
) -> list[tuple[str, str]]:
    rows = connection.execute(
        f"DESCRIBE SELECT * FROM read_parquet({sql_literal(path)})"
    ).fetchall()
    return [(row[0], row[1]) for row in rows]


def validate_observations(
    connection: duckdb.DuckDBPyConnection, path: Path
) -> dict[str, object]:
    expected = [
        ("id", "BIGINT"),
        ("decimalLatitude", "DECIMAL(8,3)"),
        ("decimalLongitude", "DECIMAL(8,3)"),
        ("taxonID", "BIGINT"),
        ("taxonRank", "VARCHAR"),
        ("eventDate", "DATE"),
    ]
    schema = parquet_schema(connection, path)
    normalized = [(name, data_type.replace(" ", "")) for name, data_type in schema]
    if normalized != expected:
        raise UpdateError(f"Unexpected observations.parquet schema: {schema}")
    row = connection.execute(
        f"""
        SELECT COUNT(*), COUNT(DISTINCT taxonID), MIN(eventDate), MAX(eventDate),
               COUNT(*) FILTER (
                   WHERE id IS NULL OR decimalLatitude IS NULL
                      OR decimalLongitude IS NULL OR taxonID IS NULL
                      OR eventDate IS NULL
               )
        FROM read_parquet({sql_literal(path)})
        """
    ).fetchone()
    if not row or row[0] == 0 or row[4] != 0:
        raise UpdateError(f"Observation validation failed: {row}")
    return {
        "rows": row[0],
        "taxa": row[1],
        "first_date": row[2],
        "last_date": row[3],
    }


def validate_taxonomy(
    connection: duckdb.DuckDBPyConnection, path: Path
) -> dict[str, int]:
    expected = [("id", "INTEGER"), ("parent_id", "INTEGER")]
    schema = parquet_schema(connection, path)
    if schema != expected:
        raise UpdateError(f"Unexpected taxonomy.parquet schema: {schema}")
    row = connection.execute(
        f"""
        SELECT COUNT(*), COUNT(DISTINCT id),
               COUNT(*) FILTER (WHERE id = parent_id)
        FROM read_parquet({sql_literal(path)})
        """
    ).fetchone()
    if not row or row[0] == 0 or row[0] != row[1] or row[2] != 0:
        raise UpdateError(f"Taxonomy validation failed: {row}")
    return {"rows": row[0]}


def stage_sanitized_cache(cache_path: Path, staging_directory: Path) -> Path | None:
    """Remove descendant lists that were calculated from the old taxonomy."""
    if not cache_path.exists():
        return None
    try:
        with cache_path.open("r", encoding="utf-8") as source:
            cache = json.load(source)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        status(f"Warning: leaving unreadable taxon cache unchanged: {error}")
        return None
    if not isinstance(cache, dict):
        status("Warning: leaving non-object taxon cache unchanged.")
        return None
    stale_keys = [key for key in cache if key.endswith("_descendants")]
    if not stale_keys:
        return None
    for key in stale_keys:
        del cache[key]
    staged = staging_directory / "taxon_cache.json.new"
    with staged.open("w", encoding="utf-8") as output:
        json.dump(cache, output, indent=2)
        output.write("\n")
    status(f"Prepared taxon cache with {len(stale_keys):,} stale descendant entries removed.")
    return staged


def update_databases(
    observation_archive: Path | None,
    taxonomy_archive: Path | None,
    output_directory: Path,
    *,
    keep_archives: bool = False,
    backfill_extra: Path | None = None,
    work_directory: Path | None = None,
) -> tuple[dict[str, object] | None, dict[str, int] | None]:
    """Build, validate, install, and clean up the databases whose archives are given.

    Pass None for an archive to keep that database as it is. The CSVs are read
    straight from the archives. DuckDB spills into *work_directory* (default:
    *output_directory*); the new Parquet files are staged beside the installed
    ones so each swap is an atomic rename.
    """
    if observation_archive is None and taxonomy_archive is None:
        raise ValueError("nothing to build")
    output_directory.mkdir(parents=True, exist_ok=True)
    output_directory = output_directory.resolve()
    work_directory = (work_directory or output_directory).resolve()
    work_directory.mkdir(parents=True, exist_ok=True)
    archives = [
        archive.resolve()
        for archive in (observation_archive, taxonomy_archive)
        if archive is not None
    ]
    observation_stats: dict[str, object] | None = None
    taxonomy_stats: dict[str, int] | None = None

    with tempfile.TemporaryDirectory(
        prefix=".inat-db-update-", dir=output_directory
    ) as staging_name, tempfile.TemporaryDirectory(
        prefix=".inat-db-work-", dir=work_directory
    ) as work_name:
        staging = Path(staging_name)
        staged_observations = staging / "observations.parquet.new"
        staged_taxonomy = staging / "taxonomy.parquet.new"

        connection = configure_duckdb(Path(work_name))
        try:
            if observation_archive is not None:
                build_observations_parquet(
                    connection, observation_archive.resolve(), staged_observations
                )
                observation_stats = validate_observations(connection, staged_observations)
                status(
                    "Validated observations: "
                    f"{observation_stats['rows']:,} rows, "
                    f"{observation_stats['taxa']:,} taxa, "
                    f"{observation_stats['first_date']} through "
                    f"{observation_stats['last_date']}."
                )
            if taxonomy_archive is not None:
                build_taxonomy_parquet(connection, taxonomy_archive.resolve(), staged_taxonomy)
                taxonomy_stats = validate_taxonomy(connection, staged_taxonomy)
                status(f"Validated taxonomy: {taxonomy_stats['rows']:,} taxa.")
        finally:
            connection.close()

        # Each replace is atomic. Clear old descendant results first so even an
        # unlikely later replacement failure cannot pair a new hierarchy with
        # cached results calculated from the old one.
        if taxonomy_stats is not None:
            staged_cache = stage_sanitized_cache(
                output_directory / "taxon_cache.json", staging
            )
            if staged_cache is not None:
                os.replace(staged_cache, output_directory / "taxon_cache.json")
            os.replace(staged_taxonomy, output_directory / "taxonomy.parquet")
        if observation_stats is not None:
            os.replace(staged_observations, output_directory / GBIF_BASE_NAME)
            merge_observations(
                output_directory, backfill_extra, work_directory=work_directory
            )

    if not keep_archives:
        for archive in archives:
            for path in (archive, version_path(archive)):
                try:
                    path.unlink()
                except FileNotFoundError:
                    continue
                if path == archive:
                    status(f"Removed source archive {archive}.")

    status("Database update complete; only the Parquet databases are retained.")
    return observation_stats, taxonomy_stats


def merge_observations(
    output_directory: Path,
    backfill_extra: Path | None,
    *,
    work_directory: Path | None = None,
) -> dict[str, object]:
    """Write observations.parquet from the GBIF build plus backfilled rows.

    Observations present in both keep the export's row. Without backfilled
    rows the result is a hard link to the GBIF build, so no space is used.
    DuckDB spills into *work_directory* (default: *output_directory*).
    """
    base = output_directory / GBIF_BASE_NAME
    target = output_directory / "observations.parquet"
    if not base.exists():
        if not target.exists():
            raise UpdateError(f"No {GBIF_BASE_NAME} or observations.parquet to merge into.")
        # A database from before backfills existed is the export build itself.
        link_or_copy(target, base)
    staged = output_directory / ".observations.parquet.merging"
    staged.unlink(missing_ok=True)
    use_extra = backfill_extra is not None and backfill_extra.exists()
    with tempfile.TemporaryDirectory(
        prefix=".inat-merge-", dir=work_directory or output_directory
    ) as temp_name:
        connection = configure_duckdb(Path(temp_name))
        try:
            if use_extra:
                status("Merging backfilled observations into observations.parquet...")
                connection.execute(
                    f"""
                    COPY (
                        SELECT id, decimalLatitude, decimalLongitude, taxonID, taxonRank, eventDate
                        FROM read_parquet({sql_literal(base)})
                        UNION ALL
                        SELECT e.id, e.decimalLatitude, e.decimalLongitude, e.taxonID,
                               e.taxonRank, e.eventDate
                        FROM read_parquet({sql_literal(backfill_extra)}) e
                        ANTI JOIN read_parquet({sql_literal(base)}) g USING (id)
                        WHERE NOT e.removed
                    ) TO {sql_literal(staged)} (
                        FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000,
                        KV_METADATA {{{LICENSES_KEY}: 'all'}}
                    )
                    """
                )
            else:
                link_or_copy(base, staged)
            stats = validate_observations(connection, staged)
        finally:
            connection.close()
    os.replace(staged, target)
    status(
        f"observations.parquet: {stats['rows']:,} rows"
        + (" including backfilled observations." if use_extra else " (export only).")
    )
    return stats


def link_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def load_update_state(output_directory: Path) -> dict[str, object]:
    path = output_directory / STATE_NAME
    return json.loads(path.read_text()) if path.exists() else {}


def save_update_state(output_directory: Path, state: dict[str, object]) -> None:
    path = output_directory / STATE_NAME
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True))
    os.replace(temporary, path)


def built_version(
    state: dict[str, object], key: str, legacy_key: str | None = None
) -> dict[str, object] | None:
    """The release an installed database was built from, as recorded in *state*."""
    value = state.get(key)
    if isinstance(value, dict):
        return value
    # Earlier versions recorded only the export's Last-Modified.
    legacy = state.get(legacy_key) if legacy_key else None
    return {"last_modified": legacy} if isinstance(legacy, str) else None


def plan_source(
    label: str,
    url: str,
    archive: Path,
    *,
    given: bool,
    built: dict[str, object] | None,
    have_build: bool,
    force: bool,
    legacy_archive: dict[str, object] | None = None,
    member: str | None = None,
) -> tuple[bool, dict[str, object] | None, int | None]:
    """Decide whether one database must be rebuilt from iNaturalist's archive.

    Returns whether to rebuild, the release it will be built from, and the
    bytes still to download (None if unknown). Only a HEAD request is made
    unless iNaturalist has published a new file. An archive named on the
    command line is always built from and never downloaded.
    """
    if given:
        status(f"{label}: building from {archive}.")
        return True, local_archive_version(archive, url), 0
    remote = remote_version(url)
    published = remote.get("last_modified") or "unknown date"
    if have_build and not force and same_release(built, remote):
        status(f"{label}: unchanged since the last build (published {published}); nothing to download.")
        return False, remote, 0
    if force:
        reason = "--force"
    elif have_build:
        reason = f"iNaturalist published a new one on {published}"
    else:
        reason = "no database yet"
    status(f"{label}: rebuilding ({reason}).")
    return True, remote, prepare_archive(archive, remote, legacy_archive, member)


def free_gib(value: str) -> float:
    """argparse type for --min-free-gb: a finite, nonnegative number."""
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError(f"must be a finite number >= 0, not {value!r}")
    return number


def same_filesystem(first: Path, second: Path) -> bool:
    return first.stat().st_dev == second.stat().st_dev


def require_space(
    directory: Path, needed: int, keep_free: int, *, downloaded: bool = False
) -> None:
    """Refuse to go on unless *needed* bytes fit in *directory* with *keep_free* left."""
    free = shutil.disk_usage(directory).free
    if free - needed < keep_free:
        raise UpdateError(
            f"{'Not building' if downloaded else 'Not starting'}: {directory} has "
            f"{human_size(free)} free. The update needs about {human_size(needed)} "
            f"there and must leave {human_size(keep_free)} free. "
            + (
                "The downloaded archives are kept for the next run."
                if downloaded
                else "Nothing was downloaded."
            )
        )
    status(
        f"Space in {directory}: {human_size(free)} free; the update needs about "
        f"{human_size(needed)} and will leave at least {human_size(keep_free)}."
    )


def staged_bytes_estimate(
    output_directory: Path,
    *,
    observations: bool,
    taxonomy: bool,
    merge: bool = False,
    extra_bytes: int = 0,
) -> int:
    """Room the new Parquet files need beside the installed ones.

    A rebuilt observations database is staged as the export build. When
    backfilled rows are merged, observations.parquet is written again as the
    export plus *extra_bytes* of backfilled rows (without a merge it is a hard
    link to the export build). Allow a quarter for growth over the installed
    size, or 4 GiB for a first build.
    """
    needed = 0
    if observations or merge:
        installed = max(
            (
                path.stat().st_size
                for path in (
                    output_directory / GBIF_BASE_NAME,
                    output_directory / "observations.parquet",
                )
                if path.exists()
            ),
            default=0,
        )
        export = installed * 5 // 4 if installed else 4 * 1024**3
        if observations:
            needed += export
        if merge:
            needed += export + extra_bytes
    if taxonomy:
        installed_taxonomy = output_directory / "taxonomy.parquet"
        size = installed_taxonomy.stat().st_size if installed_taxonomy.exists() else 0
        needed += max(2 * size, 64 * 1024**2)
    return needed


def check_free_space(
    work_directory: Path,
    output_directory: Path,
    *,
    download_bytes: int,
    staged_bytes: int,
    min_free_bytes: int,
    downloaded: bool = False,
) -> None:
    """Check both filesystems before an update downloads or builds anything.

    The work directory needs the downloads plus DuckDB's capped temporary
    files and must keep *min_free_bytes* free. The output directory needs the
    staged Parquet files and keeps OUTPUT_RESERVE_BYTES free.
    """
    work_needed = download_bytes + DUCKDB_TEMP_LIMIT_BYTES
    if same_filesystem(work_directory, output_directory):
        require_space(
            work_directory,
            work_needed + staged_bytes,
            max(min_free_bytes, OUTPUT_RESERVE_BYTES),
            downloaded=downloaded,
        )
    else:
        require_space(work_directory, work_needed, min_free_bytes, downloaded=downloaded)
        require_space(
            output_directory, staged_bytes, OUTPUT_RESERVE_BYTES, downloaded=downloaded
        )


def upload(output_directory: Path, host: str) -> None:
    """Copy the databases to ``host`` and swap them in with sudo (asks once)."""
    import subprocess

    files = [output_directory / "taxonomy.parquet", output_directory / "observations.parquet"]
    status(f"Uploading to {host}...")
    subprocess.run(["ssh", host, "mkdir -p inatviz-data"], check=True)
    subprocess.run(["rsync", "-P", *map(str, files), f"{host}:inatviz-data/"], check=True)
    # Taxonomy first, then observations: each mv is atomic and the server
    # notices the new files on its own.
    install = (
        "set -e; d=/srv/inat-visualizer/data; for f in taxonomy observations; do "
        'sudo install -o inatviz -g inatviz -m 644 "$HOME/inatviz-data/$f.parquet" "$d/$f.parquet.new"; '
        'sudo mv "$d/$f.parquet.new" "$d/$f.parquet"; done; echo installed'
    )
    subprocess.run(["ssh", "-t", host, install], check=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild observations.parquet and taxonomy.parquet from iNaturalist's "
            "DwC-A archives when iNaturalist has published new ones, reading the "
            "CSVs straight from the ZIP files, and remove the archives after success."
        )
    )
    parser.add_argument(
        "--observations-archive",
        type=Path,
        help="build from this observation DWCA instead of checking iNaturalist "
        f"(default: <work-dir>/{OBSERVATIONS_ARCHIVE_NAME}, downloaded when needed)",
    )
    parser.add_argument(
        "--taxonomy-archive",
        type=Path,
        help="build from this taxonomy DWCA instead of checking iNaturalist "
        f"(default: <work-dir>/{TAXONOMY_ARCHIVE_NAME}, downloaded when needed)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="directory containing the app's Parquet files (default: script directory)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="where the downloaded archives and DuckDB's temporary files go "
        "(default: the output directory). Put it on a filesystem with room for "
        "the ~30 GB observation archive; nothing is extracted.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=free_gib,
        default=DEFAULT_MIN_FREE_GB,
        help="do not start, and stop downloading, if the work directory's "
        "filesystem would be left with less than this many GiB free "
        "(default: %(default)g)",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="keep the two DWCA ZIP files after a successful update",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rebuild both databases even if iNaturalist has not published new "
        "archives since the last build",
    )
    parser.add_argument(
        "--backfill-dir",
        type=Path,
        help="backfill store from backfill_observations.py (default: <output-dir>/backfill)",
    )
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="merge the backfill store as it is, without calling the iNaturalist API",
    )
    parser.add_argument(
        "--backfill-hours",
        type=float,
        help="stop fetching backfill observations after this many hours "
        "(default: until today's API budget is spent)",
    )
    parser.add_argument(
        "--upload",
        metavar="HOST",
        help="afterwards, copy the databases to HOST over ssh and install them",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_directory = args.output_dir.resolve()
    work_directory = (args.work_dir or output_directory).resolve()
    min_free_bytes = int(args.min_free_gb * 1024**3)
    observation_archive = (
        args.observations_archive.resolve()
        if args.observations_archive
        else work_directory / OBSERVATIONS_ARCHIVE_NAME
    )
    taxonomy_archive = (
        args.taxonomy_archive.resolve()
        if args.taxonomy_archive
        else work_directory / TAXONOMY_ARCHIVE_NAME
    )
    backfill_dir = (args.backfill_dir or output_directory / "backfill").resolve()
    backfill_extra = backfill_dir / "extra.parquet"

    try:
        output_directory.mkdir(parents=True, exist_ok=True)
        work_directory.mkdir(parents=True, exist_ok=True)
        state = load_update_state(output_directory)
        # The old updater noted a kept archive's release only in the state.
        # Move that note beside the archive now, before a download can replace
        # the file, so the note never describes a newer archive.
        legacy_archive = output_directory / OBSERVATIONS_ARCHIVE_NAME
        legacy_release = state.get("archive_last_modified")
        if (
            isinstance(legacy_release, str)
            and legacy_archive.exists()
            and not version_path(legacy_archive).exists()
        ):
            write_json(version_path(legacy_archive), {"last_modified": legacy_release})
        # 1. Rebuild only what iNaturalist has republished (or was given).
        rebuild_observations, observation_version, observation_bytes = plan_source(
            "GBIF export",
            OBSERVATIONS_URL,
            observation_archive,
            given=args.observations_archive is not None,
            built=built_version(state, "observations_source", "gbif_last_modified"),
            have_build=(output_directory / GBIF_BASE_NAME).exists()
            or (output_directory / "observations.parquet").exists(),
            force=args.force,
            # The old updater kept the archive in the output directory and noted
            # its release in the state rather than beside it.
            legacy_archive=(
                {"last_modified": state["archive_last_modified"]}
                if isinstance(state.get("archive_last_modified"), str)
                and observation_archive == output_directory / OBSERVATIONS_ARCHIVE_NAME
                else None
            ),
            member="observations.csv",
        )
        rebuild_taxonomy, taxonomy_version, taxonomy_bytes = plan_source(
            "Taxonomy",
            TAXONOMY_URL,
            taxonomy_archive,
            given=args.taxonomy_archive is not None,
            built=built_version(state, "taxonomy_source"),
            have_build=(output_directory / "taxonomy.parquet").exists(),
            force=args.force,
            member="taxa.csv",
        )
        rebuild = rebuild_observations or rebuild_taxonomy
        # Backfilled rows are merged into a full new copy of observations.parquet
        # even when neither archive changed, so that needs room too.
        merge = backfill_extra.exists() or (backfill_dir / "state.json").exists()
        staged = staged_bytes_estimate(
            output_directory,
            observations=rebuild_observations,
            taxonomy=rebuild_taxonomy,
            merge=merge,
            extra_bytes=backfill_extra.stat().st_size if backfill_extra.exists() else 0,
        )
        if rebuild or merge:
            if observation_bytes is None or taxonomy_bytes is None:
                status("A download's size is unknown; it checks free space as it goes.")
            check_free_space(
                work_directory,
                output_directory,
                download_bytes=(observation_bytes or 0) + (taxonomy_bytes or 0),
                staged_bytes=staged,
                min_free_bytes=min_free_bytes,
            )
        # 2. Fetch backfill observations first, so one merge covers both.
        if (backfill_dir / "state.json").exists():
            import backfill_observations as backfill

            try:
                store = backfill.Store(backfill_dir)
            except backfill.BackfillError as error:
                raise UpdateError(f"{error}; stop it first, or pass --backfill-dir") from None
            with store:
                if not args.no_fetch:
                    client = backfill.ApiClient(store.state)
                    deadline = (
                        time.monotonic() + args.backfill_hours * 3600
                        if args.backfill_hours
                        else None
                    )
                    try:
                        outcome = backfill.run(store, client, deadline=deadline)
                        status(f"Backfill: {outcome}.")
                    except backfill.BackfillError as error:
                        status(f"Backfill stopped ({error}); merging what is stored.")
                status(f"Backfill store holds {store.compact():,} observations.")
        if rebuild:
            if rebuild_observations and args.observations_archive is None:
                observation_version = ensure_archive(
                    observation_archive,
                    OBSERVATIONS_URL,
                    observation_version,
                    min_free_bytes=min_free_bytes,
                    member="observations.csv",
                )
            if rebuild_taxonomy and args.taxonomy_archive is None:
                taxonomy_version = ensure_archive(
                    taxonomy_archive,
                    TAXONOMY_URL,
                    taxonomy_version,
                    min_free_bytes=min_free_bytes,
                    member="taxa.csv",
                )
            # The downloads are on disk now; a size HEAD did not report was not
            # budgeted beforehand, so check the build's own needs again.
            check_free_space(
                work_directory,
                output_directory,
                download_bytes=0,
                staged_bytes=staged,
                min_free_bytes=min_free_bytes,
                downloaded=True,
            )
            update_databases(
                observation_archive if rebuild_observations else None,
                taxonomy_archive if rebuild_taxonomy else None,
                output_directory,
                keep_archives=args.keep_archives,
                backfill_extra=backfill_extra,
                work_directory=work_directory,
            )
            # Record what was built. A given archive that is not iNaturalist's
            # current file has no known release, so the next run rebuilds. An
            # unchanged source records the release it matched, which also
            # carries a legacy gbif_last_modified over before it is dropped.
            for rebuilt, key, version in (
                (rebuild_observations, "observations_source", observation_version),
                (rebuild_taxonomy, "taxonomy_source", taxonomy_version),
            ):
                if version:
                    state[key] = version
                elif rebuilt:
                    state.pop(key, None)
            for obsolete in ("gbif_last_modified", "archive_last_modified"):
                state.pop(obsolete, None)
            save_update_state(output_directory, state)
        if not rebuild_observations:
            # 3. Merge new backfill rows into the existing export build.
            merge_observations(
                output_directory, backfill_extra, work_directory=work_directory
            )
        if args.upload:
            upload(output_directory, args.upload)
    except (UpdateError, duckdb.Error, OSError) as error:
        print(f"Database update failed: {error}", file=sys.stderr)
        return 1
    except subprocess_error() as error:
        print(f"Upload failed: {error}", file=sys.stderr)
        return 1
    return 0


def subprocess_error() -> type[BaseException]:
    import subprocess

    return subprocess.CalledProcessError


if __name__ == "__main__":
    raise SystemExit(main())
