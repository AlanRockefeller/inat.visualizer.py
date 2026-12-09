# Changelog

All notable changes to the iNaturalist Seasonal Visualizer are documented here.

## [Unreleased]

### Added

- **Web version** at https://visualizer.dikarya.us/: a FastAPI server
  (`webapp/`) and a Leaflet/Chart.js page offering the seasonal graph and the
  abundance map from the local database. The DuckDB queries moved into
  `inat_core.py`, which the desktop app and the server share. `deploy/` holds
  the systemd units, nginx snippet, weekly database-update timer and deploy
  script.
- A GitHub Actions workflow now runs the test suite on every push and pull
  request.

### Changed

- **The database updater no longer extracts the CSVs.** It reads
  `observations.csv` and `taxa.csv` straight out of the ZIP archives, so a
  rebuild needs room for the ~30 GB archive instead of the 100+ GB CSV inside
  it. `--work-dir` puts the archives and DuckDB's temporary files on another
  disk. The updater will not start, and stops downloading, if that disk would
  be left with less than `--min-free-gb` free (default 10 GiB).
- **The updater downloads only what iNaturalist has republished.** The
  observation and taxonomy archives are each checked with a HEAD request and
  rebuilt only when they changed. A download interrupted or kept by a failed
  run is resumed or reused, and a partial download of an older release is
  discarded instead of being resumed onto the new one.
- **dikarya.us rebuilds the database itself.** The weekly timer is enabled. It
  keeps the archives on `/data`, leaves at least 50 GiB free there and never
  calls the iNaturalist API from the server.

### Fixed

- **Saving settings no longer breaks the next launch.** Coordinates saved as
  numbers came back from QSettings as floats, which the text fields rejected
  during startup.
- **Export Data** works again for local searches and now writes the taxon ID
  of live iNaturalist records (previously always empty).
- **Export Graph** keeps its metadata block for all-organisms searches and
  honours the PNG choice instead of forcing `.jpg`.
- **Searches near the antimeridian** (Fiji, the Aleutians, Chukotka) no
  longer miss observations on the other side of 180° longitude, and a search
  circle that contains a pole now covers every longitude.
- Choosing a graph colour recolours the current graph instead of starting a
  new live iNaturalist search. Changing the font size no longer adds a
  duplicate history entry.
- Clicking an older history item shows that search's own graph; previously it
  replotted the newest observations under the old label. The ten most recent
  seasonal searches keep their observations in memory.
- Live searches that match more than 10,000 observations now plot the
  observations iNaturalist returns and warn, instead of failing outright.
- Web: cancelling in the browser now stops the query on the server and frees
  its slot; daily bins follow a leap-year calendar so chart labels match the
  dates; taxonomy expansion runs under the same memory, time and concurrency
  limits as other queries and survives a parent cycle; results computed while
  the weekly database swap lands are not cached; CSV downloads scan the file
  once.

## [1.0.9] - 2026-09-28

### Added

- **Abundance map mode:** pick an organism and a time of year (the season can
  wrap across the new year) to see where in the world it is observed most. It
  shows a heatmap on an OpenStreetMap base map and a ranked top-25 list with
  place names. Ranking is by raw count or by share of all observations in the
  area, which corrects for observer effort. **Graph seasonality here** jumps
  from a hotspot to its seasonal graph. Requires the local database.
  A **Hide map** button shows just the observation cells on a black
  background, and a season picker offers presets (months, seasons, around
  today) plus plain month/day menus.

### Fixed

- Local searches for higher taxa with many descendants (such as Agaricales,
  about 30,000 taxon IDs) are now roughly 100× faster. Taxon filters are loaded
  into a DuckDB temporary table instead of a huge literal `IN (...)` list.
- Map tiles now line up with the search circle and heatmap at continental and
  world zoom levels. Web-Mercator tiles are resampled to the map's
  latitude/longitude axes.
- Recognize OpenStreetMap's "Access blocked" placeholder tile, which is served
  with a success status. It is no longer cached or shown as map content, and
  previously cached copies are removed.

## [1.0.8] - 2026-07-20

### Changed

- Make the map feature work a whole lot better.

## [1.0.7] - 2026-07-18

- Allow users to search by location names in the map

## [1.0.6] - 2026-07-17

### Added

- Add a Cancel Search button for live and local searches.

### Fixed

- App now starts a lot faster
- Keep the app responsive while it gets live iNaturalist data, and show progress
  so the user knows the search is still running.
- Bound the live API response cache, prune expired entries, and reclaim space
  from the oversized legacy pyinaturalist cache.
- Default the search end date to today instead of limiting live searches to the
  newest date in the periodically refreshed local database.

### Changed

- Package release applications in PyInstaller one-folder mode to avoid
  extracting the full dependency bundle on every launch.
- Remove the extra search mode message from the sidebar.
- Store the API response cache in the app data directory with a configurable
  `128 MB` default budget.
- Rely on pyinaturalist's built-in GET rate limiter and log concise live-search
  summaries instead of full request URLs and HTTP headers.

## [1.0.5] - 2026-07-17

### Changed

- Add step-by-step Windows SmartScreen and macOS Gatekeeper instructions to
  every GitHub release, and keep the version-neutral installation guide in the
  repository for easy reference.

## [1.0.4] - 2026-07-17

### Changed

- Make the splash screen not always on top

## [1.0.3] - 2026-07-17

### Added

- Add a resumable DWCA database updater that rebuilds and validates both local
  Parquet databases, invalidates stale taxonomy descendant caches, and removes
  the large raw inputs after a successful atomic replacement.
- Check installed local databases for differently sized remote versions with
  HEAD requests, ask before downloading, and atomically replace completed files.

### Fixed

- Keep Windows startup dialogs in front of the splash screen so the optional
  database download choice cannot be hidden behind an uncloseable topmost window.
- Prevent false update prompts after a locally generated database is copied to
  the web server by comparing file sizes instead of `Last-Modified` timestamps
  and using the observation database as the coordinated release marker.
- Keep ISO year-boundary observations in a fixed 52-week seasonal graph by
  assigning January boundary dates to week 1 and December dates to week 52.
- Preserve HTTP error status codes for falsey `requests` responses and include a
  bounded response-body excerpt in diagnostics.

### Changed

- Rotate application logs at 2 MiB with two backups, record versioned startup
  markers, and move per-taxon cache-loading details from INFO to DEBUG.

## [1.0.2] - 2026-07-17

### Changed

- Reduce the main-screen settings and database-statistics text to half the
  welcome-instruction font size, and move Fetch Taxon IDs from the sidebar to
  the File menu.
- Make dark mode the default on a clean installation while preserving each
  user's explicitly saved light/dark preference.
- Recalculate graph-text contrast from the graph background and recolor
  existing placeholder, annotation, and legend text when switching themes.
- Make the approximately 1 GB local Parquet database optional at startup. The
  choice dialog now explains local-search speed and storage benefits versus the
  online API's connectivity and rate-limit tradeoffs.
- Allow the application to continue in API-only mode when the user skips the
  database download or a download fails, and visibly disable local-data graphing
  when the observation database is unavailable.
- Rename the graph buttons to clarify the choice between local database results
  and live iNaturalist data, and reflect those names in the welcome instructions.

## [1.0.1] - 2026-07-17

### Fixed

- Pin `requests-ratelimiter` and `pyrate-limiter` to versions compatible with
  `pyinaturalist 0.19.0`, fixing the `BucketFullException` startup crash in the
  packaged Windows and macOS applications.
- Store logs, downloaded Parquet databases, and caches in a writable per-user
  application data directory in packaged applications.
- Run local DuckDB searches in a background worker so the interface remains
  responsive, and cleanly stop the worker when the application closes.
- Use POST requests when large taxon filters would exceed a safe URL length.

### Changed

- Publish separate macOS downloads for Apple Silicon and Intel processors.
- Add dependency and frozen-application smoke tests to the release workflow.
- Add application, Windows executable, and macOS bundle version metadata.

## [1.0.0] - 2026-06-14

### Added

- Initial cross-platform release for Windows, macOS, and Linux.
- Seasonal plotting from the iNaturalist API or local Parquet databases.
- Interactive map, taxonomy expansion, caching, themes, and data/graph export.
