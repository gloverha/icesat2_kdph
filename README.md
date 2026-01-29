# Comparison: `01_find_all_stationsErddaps1.py` vs `01_find_all_stationsErddaps.py`

Both scripts perform the same two-step workflow:

1. **Step 1** -- Search a list of ERDDAP servers for datasets within a time range.
2. **Step 2** -- Fetch detailed metadata (time/spatial coverage) for each dataset and label it with keyword tags (buoy, glider, chl, etc.).

The table below summarises every significant difference between the two files.

---

## High-Level Summary

| Aspect | `01_find_all_stationsErddaps1.py` (Original) | `01_find_all_stationsErddaps.py` (Refactored) |
|---|---|---|
| **Concurrency model** | `concurrent.futures.ThreadPoolExecutor` (thread-based) | `asyncio` + `aiohttp` (async I/O) |
| **HTTP requests** | Synchronous `pd.read_csv(url)` (urllib under the hood) | Async `aiohttp.ClientSession.get()`, then `pd.read_csv(StringIO(text))` |
| **Request timeout** | None (relies on system default) | Explicit `timeout=30` seconds on every request |
| **Bad CSV lines** | No handling (`pd.read_csv` default) | `on_bad_lines="skip"` -- silently skips malformed rows |
| **Progress bar** | `tqdm` (synchronous) | `tqdm.asyncio` (async-aware) |
| **Code comments** | English | Chinese (中文) |
| **Entry point** | Synchronous `if __name__ == "__main__":` block | `async def main()` invoked via `asyncio.run(main())` |

---

## Detailed Differences

### 1. Concurrency Model

**Original** uses `ThreadPoolExecutor(max_workers=30)` with `executor.map()`:

```python
with ThreadPoolExecutor(max_workers=30) as executor:
    results = list(tqdm(
        executor.map(process_erddap_server, erddap_links), ...))
```

**Refactored** uses `asyncio.Semaphore(concurrency)` + `aiohttp`:

```python
sem = asyncio.Semaphore(concurrency)
async with aiohttp.ClientSession() as session:
    tasks = [_fetch_dataset_ids(session, sem, url, constraints) ...]
    results = await tqdm_async.gather(*tasks, ...)
```

The async approach avoids the overhead of OS threads and allows more efficient multiplexing of I/O-bound network calls.

### 2. HTTP Request & CSV Parsing

| | Original | Refactored |
|---|---|---|
| How data is fetched | `pd.read_csv(url)` directly reads from URL | `session.get(url)` fetches text, then `pd.read_csv(StringIO(text))` |
| Timeout | None | 30 seconds |
| Bad lines | Default (raises error) | `on_bad_lines="skip"` |

The refactored version decouples the HTTP fetch from CSV parsing, giving finer control over timeouts and error handling.

### 3. Metadata Extraction (Step 2)

**Original** -- repeats a try/except block for each of the 6 metadata fields:

```python
try:
    result["time_coverage_start"] = df.loc[...].item()
except:
    pass
try:
    result["time_coverage_end"] = df.loc[...].item()
except:
    pass
# ... repeated 4 more times for lat/lon fields
```

**Refactored** -- uses a helper function to eliminate repetition:

```python
def _pick(attr):
    try:
        return df.loc[df["Attribute Name"] == attr, "Value"].item()
    except Exception:
        return np.nan

for col in ["time_coverage_start", "time_coverage_end",
            "geospatial_lat_min", "geospatial_lat_max",
            "geospatial_lon_min", "geospatial_lon_max"]:
    base[col] = _pick(col)
```

### 4. Column Existence Checks

**Original** directly calls `df["Variable Name"].str.contains(...)` without verifying the column exists. If the server returns unexpected CSV, this will raise a `KeyError`.

**Refactored** adds explicit guards:

```python
if "Variable Name" not in df.columns:
    return base
```

and later:

```python
if "Attribute Name" not in df.columns or "Value" not in df.columns:
    return base
```

### 5. Cache / Pickle Handling

| | Original | Refactored |
|---|---|---|
| Step 2 output filename | `Saved_all_relevant_stations.pkl` | `Saved_all_relevant.pkl` |
| Filename configurable? | Yes -- passed as function parameter | No -- hardcoded as default argument |
| Corrupt pickle recovery | Wraps `pd.read_pickle()` in try/except with fallback | No try/except -- will crash on corrupt file |

### 6. `check_sum` Column Initialisation

**Original** initialises `FF["check_sum"] = 1` in Step 1, then resets it to `np.nan` at the start of Step 2.

**Refactored** does **not** create `check_sum` in Step 1. It only appears in Step 2 metadata results.

### 7. Imports

| Original only | Refactored only |
|---|---|
| `concurrent.futures` | `asyncio` |
| `urllib.request` (imported but unused) | `aiohttp` |
| `tqdm.tqdm` | `tqdm.asyncio` |
| -- | `io.StringIO` |

### 8. Minor Differences

- **File loading**: Original uses `open('erddaps.json')` without a context manager and prints `erddap_links`. Refactored uses `with open(...) as f:` and does not print.
- **Function naming**: Original uses `search_erddap_servers` / `process_metadata`. Refactored uses `search_erddap_servers_async` / `process_metadata_async` plus private helpers `_fetch_dataset_ids` / `_fetch_metadata`.
- **Keyword count printing**: Original prints `len(FF[FF[kwd] == True])`. Refactored prints `df_final[kw].sum()` (equivalent but more concise).

---

## Which to Use?

- **`01_find_all_stationsErddaps.py`** (refactored/async) is recommended for production runs. It provides explicit timeouts, better error resilience, cleaner code, and async I/O which scales better for large numbers of concurrent HTTP requests.
- **`01_find_all_stationsErddaps1.py`** (original/threaded) is simpler to understand and debug, and may be preferred if `aiohttp` is not available in the environment.

> **Note:** The two scripts produce the same output files (`initial_erddap_stations.pkl`, `initial_erddap_stations.csv`, `erddap_station_search_results_labeled.csv`) but use **different Step 2 pickle filenames** (`Saved_all_relevant_stations.pkl` vs `Saved_all_relevant.pkl`). Be aware of this when switching between scripts.

---
---

# Comparison: `01_find_all_stations_github_run.ipynb` vs `01_find_all_stations_github.ipynb`

## Key Finding: Source Code Is Identical

The two notebooks contain **exactly the same source code** across all 7 cells. The only differences are in the **saved cell outputs**, which result from being executed at different times against live ERDDAP servers.

Both notebooks follow a 3-step workflow (run sequentially in a single for-loop without parallelism):

1. **Cell 4 (Step 1)** — Loop through all ERDDAP server URLs sequentially and collect Dataset IDs.
2. **Cell 5 (Step 2)** — Loop through every discovered dataset, fetch metadata, and filter by search terms (`chl|turb|sedi|par|phot|secchi|ssc`).
3. **Cell 6 (Step 3)** — Loop through the filtered datasets again to label each with keyword tags (buoy, glider, ship, etc.).

---

## Output Differences by Cell

| Cell | Description | `_github_run.ipynb` | `_github.ipynb` |
|---|---|---|---|
| Cell 1 (pip install) | `# pip install --quiet erddapy` | No output | `"Note: you may need to restart the kernel to use updated packages."` |
| Cell 3 (load JSON) | `print(erddap_links)` | Prints full array of 62 ERDDAP URLs | Prints only `(62,)` (shape) |
| Cell 4 (Step 1) | Search all servers | Found **32,791** datasets | Found **32,426** datasets (365 fewer) |
| Cell 5 (Step 2) | Metadata filtering | Output too large to display | Shows progress counter (0, 100, 200, ... 32400) |
| Cell 6 (Step 3) | Keyword labeling | Output too large to display | No output saved |

### Why the Outputs Differ

- **Dataset count difference (32,791 vs 32,426):** ERDDAP servers are live services. The number of available datasets changes over time as servers add, remove, or update data. The two notebooks were simply run on different dates.
- **`print(erddap_links)` output difference:** Both use the same `print()` call on a NumPy array. The `_github.ipynb` output showing `(62,)` instead of the full array suggests that particular output cell was overwritten or the notebook was partially re-executed in an environment with different display settings.
- **Pip install message:** The `_github.ipynb` run triggered a kernel restart note, indicating the `erddapy` package was installed or updated during that session.

---

## Shared Characteristics (Both Notebooks)

| Aspect | Value |
|---|---|
| Concurrency | **None** — all loops are sequential `for jj in range(len(FF))` |
| HTTP requests | Synchronous `pd.read_csv(url)` |
| Timeout | None (system default) |
| Time range | `2018-10-01` to `2024-01-01` |
| Search terms | `chl\|turb\|sedi\|par\|phot\|secchi\|ssc` |
| Keywords | buoy, glider, ship, turbid, ssc, photo, chl, radiation |
| Step 2 output | `all_relevant_stations.pkl`, `erddap_station_search_results.csv` |
| Step 3 output | `labeled_relevant_stations.pkl` |

---

## Relationship to the `.py` Scripts

The notebooks are the **original exploratory implementation**. The `.py` scripts are refactored versions derived from them:

| | Notebooks (`_github` / `_github_run`) | `01_find_all_stationsErddaps1.py` | `01_find_all_stationsErddaps.py` |
|---|---|---|---|
| Format | Jupyter notebook | Python script | Python script |
| Concurrency | Sequential for-loops | `ThreadPoolExecutor` (30 threads) | `asyncio` + `aiohttp` (30 concurrent) |
| Steps | 3 separate cells (Step 2 and Step 3 are split) | 2 functions (metadata + labeling merged into one) | 2 async functions (metadata + labeling merged into one) |
| Caching | None — must re-run from scratch | Pickle-based caching with `--force-rerun` flags | Pickle-based caching with `--force-rerun` flags |
| CLI arguments | None | `argparse` | `argparse` |
| Progress display | `print(jj)` every 100 iterations | `tqdm` progress bar | `tqdm.asyncio` progress bar |

The main structural change from notebooks to scripts is that **Step 2 (metadata filtering) and Step 3 (keyword labeling) were merged into a single pass**, eliminating the need for a redundant third loop over all datasets.
