# iNaturalist Seasonal Visualizer

# By Alan Rockefeller - September 28, 2026

Current source version: **1.0.9**. See [CHANGELOG.md](CHANGELOG.md) for release
details.

A desktop GUI app for exploring **seasonal patterns in iNaturalist observations** within a geographic radius. Search by organism (anything from a genus/species to higher taxa like _Agaricales_), choose a date range, and plot observation frequency by **day**, **week**, or **month** of the year.

The app supports two search sources:

- **Graph with local data (fast, offline-ish):** Queries a local `observations.parquet` file using DuckDB (recommended).
- **Graph with live iNat data (online):** Queries the iNaturalist API via `pyinaturalist` (slower and rate-limited, but works without local data).

It can also answer the reverse question. The **Abundance map** mode takes an organism and a time of year (for example Oct 1 – Nov 30) and maps **where in the world** it is observed most. It scans the whole local database in about a second, even for higher taxa like _Agaricales_.

It also includes an **interactive map dialog** (OpenStreetMap tiles) to set coordinates and radius visually, plus export options for both graphs and data.

---

## Features

- **Interactive GUI** (PyQt6 + Matplotlib) with a sidebar of search controls and a live plot.
- **Local database mode** using DuckDB against `observations.parquet` for fast queries.
- **Abundance map mode**: pick an organism and a time of year to see where in the world it is observed most, as a heatmap plus a ranked list of place names (local database).
- **Taxonomy expansion** using `taxonomy.parquet` to include _all descendant taxa_ of a selected organism (recursive query).
- **Taxon cache** (`taxon_cache.json`) to avoid repeated API lookups and repeated descendant expansion.
- **Interactive map picker** for latitude/longitude + radius:
  - OpenStreetMap tile fetching
  - **RAM LRU cache** and **disk cache** with pruning
  - Place search, familiar click/drag navigation, and a draggable radius handle
- **Progress widget** for long operations:
  - Download progress for required Parquet files
  - API pagination and rate limiting feedback
  - Local query “estimate” + completion messaging
- **Theme and appearance controls**
  - Dark mode by default, with a persistent light/dark mode toggle
  - Graph color, graph background color, window background color
  - Adjustable app font and graph font sizes (saved via QSettings)
- **Export**
  - Export current plot as JPG/PNG with metadata
  - Export observation data to CSV

---

## Screenshots

- Optional splash screen: `splash_screen.jpg` in the current working directory (CWD).

---

## Web version

A browser version of the two local-database modes, the seasonal graph and the
abundance map, runs at **https://visualizer.dikarya.us/**. It is a FastAPI server
(`webapp/server.py`) that shares its DuckDB queries with the desktop app through
`inat_core.py`. The page itself is plain HTML/JS using Leaflet and Chart.js.
[deploy/README.md](deploy/README.md) covers server setup: systemd, nginx, the
OSM tile cache and weekly database updates.

---

## Download (prebuilt apps for Windows & macOS)

The easiest way to get started — no Python required — is to grab the latest build
from the [**Releases**](https://github.com/AlanRockefeller/inat.visualizer.py/releases)
page. See the [Windows, macOS, and Linux installation guide](INSTALL.md) for the
first-launch security steps required by the unsigned Windows and unnotarized
macOS builds. The same guide is included automatically on every GitHub release
page.

### Creating a release

After updating `inat_visualizer_version.py` and `CHANGELOG.md`, commit and push
`main`, then run:

```bash
./build-release.sh
```

The script reads the version from the codebase, validates that local `main`
matches `origin/main`, and pushes the matching version tag. That tag triggers
the GitHub workflow that builds, smoke-tests, and publishes every platform
artifact. Use `./build-release.sh --dry-run` to perform the checks without
creating a tag.

---

## Requirements (running from source)

The app is cross-platform (Windows, macOS, Linux) and targets **Python 3.12**.

- Qt backend: PyQt6
- Matplotlib backend: `QtAgg`

On **Linux** only, Qt runs under XWayland to avoid a Wayland protocol crash
(the app sets `QT_QPA_PLATFORM=xcb` automatically) and needs a couple of system libs:

```bash
sudo apt-get install -y libxcb-cursor0 libxkbcommon-x11-0
```

Windows and macOS need no extra system packages.

---

## Installation (from source)

### Option A — pip (any OS)

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

### Option B — conda

```bash
conda create -n inat_env python=3.12
conda activate inat_env
pip install -r requirements.txt
```

> The program includes an environment self-check. Missing packages stop startup;
> version differences are logged as warnings but do not prevent the app from running.

---

## Data files (optional; enables local-data graphing and taxonomy expansion)

The application uses two Parquet files in its runtime data directory. Sizes
depend on the source snapshot; the July 2026 DWCA rebuild produced:

- `observations.parquet` (~1.6 GB)
- `taxonomy.parquet` (~6.2 MB)

The older hosted snapshots downloaded by the app are approximately 1.02 GB and
8.7 MB, respectively.

If either is missing at startup, the app offers two choices:

- **Download Local Database:** uses approximately 1 GB of disk space and enables
  faster local observation searches. The taxonomy file also expands higher taxa
  such as orders and families to their descendant species.
- **Use iNaturalist API Only:** starts immediately without the large download.
  Searches require an internet connection and may be slower or rate-limited.
  **Graph with local data** remains disabled until `observations.parquet` is
  installed.

If `observations.parquet` is already installed and only the much smaller taxonomy
file is missing, **Graph with local data** remains available; higher-taxon
expansion may be limited until the taxonomy file is downloaded.

Packaged apps store mutable files in these writable per-user locations:

- **macOS:** `~/Library/Application Support/iNat Seasonal Visualizer/`
- **Windows:** `%LOCALAPPDATA%\iNat Seasonal Visualizer\`
- **Linux:** `$XDG_DATA_HOME/iNat Seasonal Visualizer/`, or
  `~/.local/share/iNat Seasonal Visualizer/` when `XDG_DATA_HOME` is unset

Runs from source continue to use the current working directory.

The download URLs are:

- `https://images.mushroomobserver.org/observations.parquet`
- `https://images.mushroomobserver.org/taxonomy.parquet`

When the observation database is installed, startup uses a lightweight HEAD
request to compare the hosted `observations.parquet` `Content-Length` with its
installed file size. A different size means a coordinated database update is
available; the app then checks the companion taxonomy file, asks before
downloading the changed files, and atomically replaces each installed copy only
after its download completes. A matching observation file does not prompt,
regardless of `Last-Modified` timestamps or a different older taxonomy snapshot
on the server. API-only installations do not perform this update check.

### Rebuilding the local databases from iNaturalist

Run the repository's updater to rebuild both Parquet files from the current
iNaturalist Darwin Core archives:

```bash
./update_database.py
```

The script keeps the archives in its work directory (`--work-dir`, by default
the output directory, which is the repository directory). It uses a
`gbif-observations-dwca.zip` already there when its size matches the file
iNaturalist currently publishes, including one downloaded separately with
`wget`; otherwise it downloads it. It also downloads and rebuilds the separate
iNaturalist taxonomy archive required for higher-taxon searches.

Close the visualizer before running the update. The observation archive is
about 30 GB. Its CSV would expand to more than 100 GB, but the updater reads
the two CSVs the app needs straight out of the archives and never extracts
them. So it needs room for the archives, up to 10 GB of DuckDB temporary files
in the work directory, and the new Parquet files (a few GB). It will not start
if the work directory's disk would be left with less than `--min-free-gb` free
(default 10 GiB), and it stops downloading if free space falls below that. New
databases are validated before they atomically replace the installed files.
Source archives are removed after success. Use `--keep-archives` to retain the
ZIP files, or `--help` for paths and other options.

Running it again downloads nothing unless iNaturalist has published a new
archive. Each archive is checked with a HEAD request, and the taxonomy is
rebuilt separately from the observations. A download that was interrupted, or
that a failed run left behind, is resumed or reused rather than fetched again
(`--force` rebuilds anyway). The export only covers openly licensed
observations; `backfill_observations.py` fetches the rest from the iNaturalist
API, and later runs of `./update_database.py` merge them in. See
[deploy/README.md](deploy/README.md#observations-without-an-open-license).

### Expected columns

`observations.parquet` must contain:

- `eventDate`
- `decimalLatitude`
- `decimalLongitude`
- `taxonID`

If these columns are missing, local-data graphing will fail with an explanatory
error.

---

## Running

With your environment activated, run:

```bash
python visualizer.py
```

### Command-line options

```bash
python visualizer.py --lat 37.7749 --lon -122.4194 --radius 25 --scale-factor 1.5 --debug
```

Flags:

- `--lat` Latitude (default comes from saved settings)
- `--lon` Longitude (default comes from saved settings)
- `--radius` Radius in km (default comes from saved settings)
- `--scale-factor` Manual UI scale multiplier (useful for 4K/HiDPI)
- `--http-cache-max-mb` API response cache budget in MB (default: `128`)
- `--debug` Enable timestamped debug logging, including privacy-safe place-search
  summaries, qualifier/fallback decisions, map lifecycle events, and aggregate
  tile cache/network statistics

The cache budget can also be set with the
`INAT_VISUALIZER_HTTP_CACHE_MAX_MB` environment variable. The command-line
option takes precedence.

Logs go to:

- Packaged app: `inat_visualizer.log` inside the per-user application data
  directory listed above
- Source run: `inat_visualizer.log` in the current working directory

---

## Using the app

1. **Set location**
   - Type latitude/longitude (or paste `"lat, lon"` into the latitude field)
   - Or click **Choose Location on Map…** to pick a point and radius
     interactively.
   - In the map dialog, enter a country, city, park, or other iNaturalist place
     and press **Enter** or **Search** to jump there. Select a result to fit the
     map to that place; the current radius remains unchanged.
   - Drag the map to pan, click to place the center, scroll to zoom, or drag the
     white circle handle to resize the radius. Exact values remain editable in
     the **Selected area** panel.
   - Qualified searches such as `City, Country` first try the complete phrase,
     then use the qualifier to narrow matches when a fallback is needed.

2. **Choose an organism**
   - Examples: `Boletus`, `Russula brevipes`, `Agaricales`
   - Leave blank to search all organisms.

3. **Optional: exclude a taxon**
   - Example: exclude `Boletus regineus` (also expands descendants)

4. **Pick a date range**
   - Default `Date From`: `2000-01-01`
   - Default `Date To`: today's date. Local searches naturally stop at the end
     of the installed snapshot, while live searches can include newer data.

5. Choose view: **Daily / Weekly / Monthly**

6. Click:
   - **Graph with local data** (fast, when the optional database is installed)
   - **Graph with live iNat data** (online, rate-limited, and available without local data)

### Abundance map mode (where is it most abundant?)

Set **Mode** to **Abundance map** to find where an organism is observed most
during part of the year. This mode needs the local `observations.parquet`
database, because it counts every matching observation worldwide.

1. Enter an **Organism** (required) and, optionally, an **Exclude** taxon.
2. Choose the **Season**. Pick a preset (a single month, Spring/Summer/Fall/
   Winter, or "Around today (± 2 weeks)"), or set the **From** and **To** month
   and day menus directly. A range such as `Nov 15` – `Feb 10` crosses the new
   year, and the line under the pickers shows how many days are selected.
   **Date From** / **Date To** still limit which years are included.
3. Pick a **Grid** cell size (0.25°–2°).
4. Click **Map abundance (local data)**.

The map colors each grid cell by how often the organism was observed there. The
panel beside it lists the top 25 cells, labelled with iNaturalist place names
when online.

- **Rank By → Observation count** shows raw counts. These favour places with
  many iNaturalist users.
- **Rank By → Share of all observations** divides by every observation made in
  that cell during the same season. This corrects for observer effort. Cells
  with fewer than **Min Obs** observations of the organism are ignored so tiny
  samples don't dominate.
- **Hide map** removes the OpenStreetMap base map and shows only the observation
  cells on a black background, which makes the pattern easier to see. Click
  **Show map** to bring it back. The choice is remembered.
- Click a row, or a colored cell on the map, to zoom there. Then use
  **Graph seasonality here** (or double-click the row) to switch back to the
  seasonal graph for a circle covering that cell.
- **File → Export** saves the map image or the full ranked cell table as CSV.

---

## Taxon ID caching

To reduce API calls, the app stores cached results in:

- `taxon_cache.json`

This cache includes:

- Name → taxon ID
- Name → list of descendant taxon IDs (`<name>_descendants`)

There is also optional support for a manual descendant file:

- `descendant_taxons.txt`

Format:

```text
Agaricales: 117159, 48723, 12345
```

If present, it can be used as a fallback when descendant expansion via `taxonomy.parquet` fails.

---

## API response caching

Live iNaturalist responses are cached in `inat_api_cache.db` inside the runtime
data directory. Expired responses are removed automatically. The cache has a
default `128 MB` disk budget; if valid responses alone exceed that budget, the
app clears the response cache and continues normally.

Older versions used pyinaturalist's shared default cache. If that legacy cache
is oversized, the app removes its expired responses and reclaims the unused
SQLite space without deleting valid entries.

---

## Map tile caching

The map dialog and the abundance map fetch OpenStreetMap tiles and cache them:

- In RAM: LRU cache up to `MAX_CACHE_SIZE` tiles
- On disk: `tile_cache/` inside the runtime data directory, with pruning to
  ~`200 MB`

OpenStreetMap sometimes answers with its "Access blocked" placeholder image
while still reporting success. The app recognizes that image, backs off as it
would for an HTTP 403, and removes any copies that were cached earlier.

---

## Notes on iNaturalist API limits

Anonymous API usage can be rate-limited (HTTP 429 / 403). The app uses pagination and backoff, but large queries may still be slow. Local searches are better - they are much faster, and don't hit the API at all.

If you plan to do lots of API queries, you can increase limits by configuring credentials (if supported by your setup). The script references:

- `INATURALIST_APP_ID`
- `INATURALIST_APP_SECRET`

(Place them in `~/.bashrc` and restart your shell.)

---

## Troubleshooting

### Wayland / Qt crashes (Linux)

On Linux the app forces Qt onto XWayland (`QT_QPA_PLATFORM=xcb`) automatically.
If you still have rendering issues, ensure the required libs are installed:

```bash
sudo apt-get install -y libxcb-cursor0 libxkbcommon-x11-0
```

You can override the platform plugin by setting `QT_QPA_PLATFORM` yourself before
launching. (This forcing does not apply on Windows or macOS, which use their
native Qt platform plugins.)

### Environment check fails

At startup the app verifies that the required Python packages are importable.
A missing package stops startup with an install hint
(`pip install -r requirements.txt`). Version differences from the tested set are
logged as warnings only and do not block the app.

---

## Project structure (runtime artifacts)

When you run the program, it may create the following files in its runtime data
directory:

- `inat_visualizer.log` (log file)
- `taxon_cache.json` (API/taxon cache)
- `inat_api_cache.db` (bounded live API response cache)
- `database_stats.json` (cached counts for the installed observation snapshot)
- `descendant_taxons.txt` (optional manual descendant list)
- `tile_cache/` (map tile disk cache)
- `observations.parquet` + `taxonomy.parquet` (large; size varies by snapshot)

The application log rotates at 2 MiB and retains at most two backups, preventing
debug sessions or long-running installations from growing it without bound.
Home-directory paths are abbreviated with `~`; place-search text, result names,
geometry, and precise map coordinates are omitted from logs so diagnostics are
safer to share.

---

## License

MIT

[GitHub Repository](https://github.com/AlanRockefeller/inat.visualizer.py)
