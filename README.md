# analysis_rcs

Python port of MATLAB `Analysis-rcs-data` (`ProcessRCS` + `createCombinedTable`) for Summit RC+S Device JSON.

It loads one `DeviceNPC*` folder into pandas tables: time domain, accelerometer, power, FFT, adaptive, plus EventLog, StimLog, DeviceSettings stim, and detector / adaptive-stim settings. Timing matches MATLAB (including colon arithmetic used for `DerivedTime`).

`process()` is in-memory only. Saving is a separate call (`parquet` + JSON, or one HDF5 file). Off-device power (`getPowerFromTimeDomain`, `calculateNewPower`, `hannWindow`), identifier removal (`rcs_anonymize`), the combined debug table of packet clocks, and `rcsPlotter` **report** tables (power bands, events, stim, TD gaps, session index) are ported.

## Validated applications

- Public benchtop recordings from the MATLAB Analysis-rcs-data `testDataSets` folder: 250 Hz, 500 Hz, and 1000 Hz simultaneous recordings, and the off-device power example. The parity tests compare Python with MATLAB dumps of those four folders.
- 160 Summit RC+S session folders from 10 implanted devices. Each folder was processed with MATLAB `ProcessRCS` and `createCombinedTable`, and with `RcsDevice.process()` and `combined_table()`. Numeric columns were compared at an absolute tolerance of `1e-6`. These clinical recordings are not included in this repository.

| Result | Folders |
|---|---|
| Numeric tables matched within `1e-6` | 142 |
| No time-domain file; MATLAB failed, or both failed | 18 |
| Row-count or value mismatch on a folder that contained data | 0 |

On the 142 matched folders, the largest absolute difference in a compared numeric column was about `6e-14`. Python kept every event-log record. The MATLAB run used for this comparison often kept only the first event, which is the upstream `size(x, 1)` loop described below.

## Performance

Timed on Windows with MATLAB R2021b and Python 3.11. Each time is `ProcessRCS` plus `createCombinedTable` in MATLAB, or `process()` plus `combined_table()` in Python. MATLAB startup is not included. The 114 matched folders that contained time-domain data held about 28 GB of `RawDataTD.json`.

| Time-domain JSON | Folders | Median MATLAB | Median Python | Total time, MATLAB / Python |
|---|---|---|---|---|
| 1 MB or less | 4 | 2.2 s | 0.07 s | 32× |
| 1–10 MB | 24 | 2.5 s | 0.15 s | 10× |
| 10–100 MB | 21 | 3.4 s | 1.1 s | 2.1× |
| over 100 MB | 65 | 38 s | 39 s | 0.99× |
| all 114 | 114 | 24 s | 23 s | 1.0× |

Python is faster on short recordings. On the long recordings, which hold most of the samples, the two implementations took about the same total time. Python was slower on 32 of the 114 folders, all of them in the larger groups.

## Install

Python 3.11+, with numpy, pandas, pyarrow, and h5py. pytest is for tests. This package is not on PyPI yet. Install it from the repository.

### Conda (recommended)

From the repository root:

```text
conda env create -f environment.yml
conda activate rcs-py
pip install -e ".[dev]"
```

`environment.yml` creates an env named `rcs-py` (Python 3.11, conda-forge). Recreate it on another machine with the same commands; do not copy an existing Anaconda prefix.

If the env already exists and you only need to refresh packages:

```text
conda env update -f environment.yml --prune
```

### Pip only

```text
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

`requirements.txt` lists the same packages if a tool expects that file.

---

## Usage

```python
from analysis_rcs import (
    RcsDevice,
    RcsProcessedData,
    get_power_from_time_domain,
    calculate_new_power,
    rcs_anonymize,
)

dev = RcsDevice("SessionXXXXXXXX/DeviceNPCXXXXX")
result = dev.process()

td = result.time_domain
print(td[["localTime", "DerivedTime", "key0"]].head())

table = result.combined_table()  # all non-empty streams
frames = result.to_pandas()      # dict[str, DataFrame]

result.save()  # ./Output/<DeviceFolder>/  (parquet + json)
loaded = RcsProcessedData.load("./Output/DeviceNPCXXXXX")
```

---

## Input: Device folder

Pass the **Device** directory (not the Session parent). It must contain at least `DeviceSettings.json`. Other JSON files are optional; missing streams become `None`.

```text
SessionXXXXXXXX/
└── DeviceNPCXXXXX/          ← path for RcsDevice(...)
    ├── DeviceSettings.json  required
    ├── RawDataTD.json
    ├── RawDataAccel.json
    ├── RawDataPower.json
    ├── RawDataFFT.json
    ├── AdaptiveLog.json
    ├── StimLog.json
    ├── EventLog.json
    └── ...
```

```python
dev = RcsDevice("SessionXXXXXXXX/DeviceNPCXXXXX")
```

`RcsDevice(folder)` raises `FileNotFoundError` if `folder` is not a directory. `process()` raises `FileNotFoundError` if `DeviceSettings.json` is missing.

---

## Optional arguments for `process()`

```python
result = dev.process(
    short_gaps_system_tick=False,
    keep_timing_debug=False,
    time_difference_tol_s=100.0,
    short_gap_s=6.0,
    backward_packet_gen_ms=500.0,
    system_tick_min_cutoff=1000.0,
    unified_step_ms=None,
)
```

Does **not** write files. Does **not** take MATLAB `processFlag`.

| Argument                 | Type           | Default | Meaning                                                                                                                                                                           |
| ------------------------ | -------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `short_gaps_system_tick` | `bool`         | `False` | MATLAB `shortGaps_systemTick`. `False`: align every chunk from corrected `PacketGenTime`. `True`: for gaps **< `short_gap_s`** (by `timestamp`), continue time with `systemTick`. |
| `keep_timing_debug`      | `bool`         | `False` | If `True`, copy packet-clock columns into `result.timing_debug` (dense floats, real NaNs) **before** they are dropped from analysis tables.                                       |
| `time_difference_tol_s`  | `float`        | `100`   | MATLAB `timeDifferenceTol` (seconds). Packets whose `PacketGenTime` vs `timestamp` drift exceeds this are rejected.                                                               |
| `short_gap_s`            | `float`        | `6`     | Gap (seconds, `timestamp`) treated as “short” when `short_gaps_system_tick=True`.                                                                                                 |
| `backward_packet_gen_ms` | `float`        | `500`   | Reject packets whose `PacketGenTime` jumps backward by more than this (ms).                                                                                                       |
| `system_tick_min_cutoff` | `float`        | `1000`  | `systemTick` units. Chunk break if `abs(expectedElapsed - diff_systemTick) > max(0.5 * expectedElapsed, cutoff)`. `1000` units = 100 ms.                                          |
| `unified_step_ms`        | `float | None` | `None`  | Step of the unified TD grid (ms). `None` → `1000 /` first TD sample rate (MATLAB).                                                                                                |

Defaults match the MATLAB `.m` sources. Changing them changes packet rejection and timestamps; leave them unless you know you want a different policy.

```python
# Same as MATLAB ProcessRCS(folder, 2, 1)
result = dev.process(short_gaps_system_tick=True)

# Keep original packet clocks for timing QA
result = dev.process(keep_timing_debug=True)
dbg = result.timing_debug["time_domain"]  # DerivedTime, timestamp, systemTick, PacketGenTime
```

---

## Output: `RcsProcessedData`

Return value of `process()`. Missing / empty streams are `None` or empty frames.

### Streams (pandas DataFrames)

Times are milliseconds (Unix epoch, same as MATLAB `DerivedTime`). `localTime` is naive datetime after applying `meta_data["UTCoffset"]` hours.

| Attribute | MATLAB | Main columns |
|---|---|---|
| `time_domain` | `timeDomainData` | `localTime`, `DerivedTime`, `key0`–`key3` (mV), `samplerate` |
| `accel` | `AccelData` | `localTime`, `newDerivedTime`, `XSamples`, `YSamples`, `ZSamples`, `samplerate` |
| `power` | `PowerData` | `localTime`, `newDerivedTime`, `Band1`–`Band8`, `FftSize`, `TDsamplerate`, masks, `samplerate` |
| `fft` | `FFTData` | `localTime`, `newDerivedTime`, `Channel`, `FftOutput`, `Units`, `FftSize`, `TDsamplerate` |
| `adaptive` | `AdaptiveData` | `localTime`, `newDerivedTime`, state, LD outputs, stim amplitude / rate, flags |

Analysis tables do **not** keep `timestamp`, `systemTick`, `PacketGenTime`, `PacketRxUnixTime`, `dataTypeSequence`, `packetsizes` (same strip as MATLAB’s main tables).

### Time base

| Attribute | Type | Meaning |
|---|---|---|
| `unified_derived_times` | `np.ndarray` | Harmonized grid from first to last TD sample, step `1000/Fs` ms (or `unified_step_ms`). |
| `device_folder` | `str` | Path that was processed. |

### Settings / logs

| Attribute | MATLAB | Typical type |
|---|---|---|
| `time_domain_settings` | `timeDomainSettings` | DataFrame |
| `power_settings` | `powerSettings` | DataFrame |
| `fft_settings` | `fftSettings` | DataFrame |
| `event_log` | `eventLogTable` | DataFrame (Python keeps **all** events; MATLAB often keeps only the first) |
| `meta_data` | `metaData` | `dict` (UTC offset, amp gains, subject/device fields, …) |
| `stim_settings` | `stimSettingsOut` | DataFrame |
| `stim_meta_data` | `stimMetaData` | `dict` |
| `stim_log_settings` | `stimLogSettings` | DataFrame |
| `detector_settings` | `DetectorSettings` | DataFrame |
| `adaptive_stim_settings` | `AdaptiveStimSettings` | DataFrame |
| `adaptive_embedded_runs_stim_settings` | `AdaptiveEmbeddedRuns_StimSettings` | DataFrame |
| `version_info` | `versionInfo` | optional |
| `timing_debug` | sparse `*_onlyTimeVariables` | `dict[str, DataFrame]` or `None` |

```python
result.meta_data["UTCoffset"]
result.time_domain["key0"]
result.accel["newDerivedTime"]
```

### `timing_debug` (only if `keep_timing_debug=True`)

Keys among `time_domain`, `accel`, `power`, `fft`, `adaptive` when that stream exists.

- TD: `DerivedTime`, `timestamp`, `systemTick`, `PacketGenTime`
- Others: `newDerivedTime`, `DerivedTime`, `timestamp`, `systemTick`, `PacketGenTime`

---

## Combined table

```python
table = result.combined_table()
table = result.combined_table(include=["time_domain", "accel"])
```

Port of MATLAB `createCombinedTable`. One row per unified time; missing samples are NaN. Default `include` is **every non-empty stream** (`time_domain`, `accel`, `power`, `fft`, `adaptive`).

| Combined column prefix | Source |
|---|---|
| `localTime`, `DerivedTime` | grid |
| `TD_key0`–`TD_key3`, `TD_samplerate` | time domain |
| `Accel_XSamples` / `Y` / `Z`, `Accel_samplerate` | accel |
| `Power_Band1`–`8`, masks, `Power_FftSize`, … | power |
| `FFT_Channel`, `FFT_FftOutput`, `FFT_FftSize`, `FFT_Units` | FFT |
| `Adaptive_*` | adaptive |

`include=["power_from_td"]` is not a combined-table stream (off-device power is a separate table; see below).

`dev.combined_table(...)` calls `process()` first if needed.

### Combined debug table (packet clocks)

MATLAB `createCombinedTable_debugTable` / `DEMO_LoadDebugTable`. Requires `process(keep_timing_debug=True)`.

```python
result = dev.process(keep_timing_debug=True)
dbg = result.combined_table_debug()
# localTime, DerivedTime, TD_systemTick, TD_timestamp, TD_PacketGenTime,
# Accel_* / Power_* / FFT_* / Adaptive_* when those streams exist
```

---

## `to_pandas()`

In-memory `dict[str, pd.DataFrame]` of present tables (not a disk format).

Typical keys: stream names, `unified_derived_times` (column `DerivedTime`), settings tables, `meta_data` / `stim_meta_data` (normalized), `combined`, `timing_debug_<stream>` and `combined_debug` when debug was requested, and `power_from_td` after it has been computed.

```python
frames = result.to_pandas()
frames["time_domain"].to_csv("td.csv", index=False)
```

---

## Save and load

```python
result.save(format="parquet", path=None, include=None)  # default
result.save(format="hdf5", path="Output/DeviceNPCXXXXX.h5")
RcsProcessedData.load(path)
dev.save(...)  # process() first if needed, then result.save(...)
```

### Arguments

| Argument | Default | Meaning |
|---|---|---|
| `format` | `"parquet"` | `"parquet"`: directory of `.parquet` + JSON sidecars. `"hdf5"`: one `.h5` file. |
| `path` | `None` | See below. |
| `include` | `None` | `None` = all present tables. List of names, or `{name: True \| [columns]}`. |

### Default `path`

| Format | When `path` is omitted |
|---|---|
| parquet | `Path.cwd() / "Output" / <DeviceFolderName>/` |
| hdf5 | `Path.cwd() / "Output" / <DeviceFolderName>.h5` |

`Output/` is created if needed. Source JSON folders are not written unless you pass that path.

```python
result.save()
# cwd/Output/DeviceNPCXXXXX/manifest.json
# cwd/Output/DeviceNPCXXXXX/time_domain.parquet
# ...

result.save(format="hdf5")
# cwd/Output/DeviceNPCXXXXX.h5
```

### `include` names

`time_domain`, `accel`, `power`, `fft`, `adaptive`, `unified_derived_times`, `combined`, `time_domain_settings`, `power_settings`, `fft_settings`, `event_log`, `stim_settings`, `stim_log_settings`, `detector_settings`, `adaptive_stim_settings`, `adaptive_embedded_runs_stim_settings`, `meta_data`, `stim_meta_data`, `version_info`, `timing_debug`, `power_from_td`, `combined_debug`.

`power_from_td` is **not** in the default save set (it is computed only when you pass it in `include` or call `get_power_from_time_domain` first). `combined_debug` is available when `keep_timing_debug=True`; pass it in `include` to write it.

`combined` is built at save time from all non-empty streams unless `include` lists a smaller stream set.

Same-length columns of one stream stay in **one** table (e.g. one `time_domain.parquet`). Nested cells (`FftOutput`, 4-wide adaptive vectors) are expanded to numeric columns when regular (`FftOutput_0`, …); dict-like cells are JSON strings.

```python
# Tables
result.save(path="Output/td_only", include=["time_domain", "meta_data"])

# Columns within a stream
result.save(
    path="Output/keys",
    include={"time_domain": ["DerivedTime", "key0", "key1"]},
)
```

### Load

```python
loaded = RcsProcessedData.load("Output/td_only")           # parquet dir
loaded = RcsProcessedData.load("Output/DeviceNPCXXXXX.h5")
```

Round-trip restores DataFrames and metadata. Combined is stored as `extras["combined"]` on load if it was written.

---

## Tests

From the repository root, with the environment activated:

```text
pytest -q
```

Unit tests run without recordings. Tests that need the public benchtop recordings, or the MATLAB dumps of those recordings, are skipped when those files are missing. This repository includes no recordings.

To compare Python with MATLAB on your own Device folders, see [tools/README.md](tools/README.md).

---

## Algorithm notes

Timing follows the MATLAB Analysis-rcs-data documentation (“How to calculate DerivedTime”, “Harmonization of DerivedTime…”). Code is in `src/analysis_rcs/timing/`. If that documentation and the `.m` sources disagree, the `.m` behavior wins.

## Notes on the MATLAB implementation

- The default packet-time tolerance is 100 seconds, matching the MATLAB copy used to validate this port. Current upstream Analysis-rcs-data uses 2 seconds. Pass `time_difference_tol_s=2.0` to match upstream.
- If every time-domain channel is disabled, Python recovers the sample rate from the channel `SR-` tags. Current upstream leaves that rate empty.
- Python keeps every event log and stim log record. Current upstream MATLAB often keeps only the first record, because `createEventLogTable` and `createStimSettingsTable` loop over `size(x, 1)` of a 1-by-N array.
- `rcs_anonymize` keeps the MATLAB file set, output folder, and identifier fields. MATLAB replaces slices of the raw text, which removes commas and writes numbers with leading zeros, so `DeviceSettings.json` is no longer valid JSON. Python replaces the values and writes valid JSON.

---

## Off-device power

Python ports of `getPowerFromTimeDomain.m` and `calculateNewPower.m`. These functions compute band power from the time-domain stream and return tables. Plotting is not included. Device FFT sizes 64 / 256 / 1024 hop as 62 / 250 / 1000 samples. Power is written at the last sample of each window (`stime + L - 1`), matching MATLAB (including MATLAB’s `stime+L <= n` off-by-one). Column `DerivedTimes` keeps the MATLAB name (typo included).

```python
import numpy as np
import pandas as pd

result = dev.process()

# calculation_type 1 (default): first power-settings row for the whole recording
combined_power, by_setting = result.get_power_from_time_domain(calculation_type=1)
# columns: localTime, DerivedTimes, Power_Band1 … Power_Band8
# by_setting is None for type 1

# calculation_type 2: one segment per power_settings row + recNum column
combined_power, by_setting = result.get_power_from_time_domain(calculation_type=2)

# One TD channel (1..4) and a custom [lo, hi] Hz band (bins with fftBins > lo and < hi)
new_power, new_settings = result.calculate_new_power(1, [8, 12.2])
# new_power columns: localTime, DerivedTimes, calculatedPower

# Optional: new FFT size / interval / Hann, then a custom band (DEMO_CalculatePowerRCS)
fft_cfg = dict(result.fft_settings["fftConfig"].iloc[0])
fft_cfg.update({"interval": 50, "size": 256, "windowLoad": "100% Hann"})
sr = float(result.fft_settings["TDsampleRates"].iloc[0][0])
num_bins = 256 // 2
bin_width = (sr / 2) / num_bins
fft_bins = np.arange(num_bins) * bin_width + bin_width / 2
new_fft = pd.DataFrame([{"TDsampleRates": [sr], "fftConfig": fft_cfg}])
new_ps = {"fftConfig": fft_cfg, "powerBands": {"fftBins": fft_bins}}
new_power, new_settings = result.calculate_new_power(
    1, [20, 23], fft_settings=new_fft, power_settings=new_ps
)

result.save(include=["power_from_td", "meta_data"])  # computes type-1 table if needed
```

`hann_window(L, "100% Hann"|"50% Hann"|"25% Hann")` is the device-style window (50%/25% use MATLAB `sethannwindow` + the L+2 trim).

---

## Anonymize raw JSON

Scrubs the same files and identifier fields as `rcs_anonymize.m`, and writes valid JSON. String fields (`DeviceId`, `PtmSerialNumber`, `RtmSerialNumber`, `SerialNumber`, `ID`) become the same number of `0` characters. Serial-number arrays keep their commas, and each element becomes `0`. `implantDate.seconds` and `BirthDateUnixTime` become `0`. Default writes `<parent>/DeviceNPC_Anonymized/` (MATLAB hard-codes that name). `replace=True` overwrites in place. Empty `[]` log files are skipped. Recording timestamps and lead location are left unchanged.

```python
from analysis_rcs import rcs_anonymize

out = rcs_anonymize(r"...\DeviceNPC700378H")              # new folder
rcs_anonymize(r"...\DeviceNPC700378H", replace=True)      # in place
```

---

## Reports (MATLAB `rcsPlotter` report methods)

DataFrames only: no printing, no `.mat`, no figures. Empty inputs return empty frames with the documented columns.

```python
bands = result.report_power_bands()
# band, td_channel, channel_label, band_hz, ld0_input, ld1_input

events = result.report_events()
# localTime first; drops battery levels and PatientID / LeadLocation / ImplantedLeads / InsImplantLocation

stim = result.report_stim_settings()
# localTime from HostUnixTime; drops GroupA–D and therapyStatus

qc = result.report_data_quality(channel=1, gap_threshold_s=6.0)
qc["summary"]    # one row: fraction captured, segment/gap stats
qc["segments"]   # gap-free TD runs (key0 for channel 1)
qc["gaps"]       # missing runs; over_threshold if duration_s > 6
```

`report_data_quality` uses the **time-domain stream** (`key0`–`key3`), not the combined table, so unified-grid padding is not counted as packet loss. Channel is 1–4. Mixed TD sample rates raise `ValueError`.

Several already-processed Device folders (a day of sessions, or left/right):

```python
from analysis_rcs import RcsDevice, session_index
import pandas as pd

results = [RcsDevice(p).process() for p in folders]
index = session_index(results)
# device_folder, subject_id, target, start_time, end_time, duration_s, n_time_domain

events = pd.concat(
    [r.report_events().assign(device_folder=r.device_folder) for r in results],
    ignore_index=True,
)
```

`session_index` does not call `process()`. `reportFolder` is not ported (it only printed paths you already have).

---

## Citation

If you use this tool, cite the software. See [`CITATION.cff`](CITATION.cff).

This library ports [Analysis-rcs-data](https://github.com/openmind-consortium/Analysis-rcs-data). Please also cite the MATLAB toolbox paper:

Sellers KK, Gilron R, Anso J, Louie KH, Shirvalkar PR, Chang EF, Little SJ, Starr PA. Analysis-rcs-data: Open-Source Toolbox for the Ingestion, Time-Alignment, and Visualization of Sense and Stimulation Data From the Medtronic Summit RC+S System. *Front Hum Neurosci.* 2021;15:714256. https://doi.org/10.3389/fnhum.2021.714256

```bibtex
@article{sellers2021analysisrcs,
  author  = {Sellers, Kristin K. and Gilron, Ro'ee and Anso, Juan and Louie, Kenneth H. and Shirvalkar, Prasad R. and Chang, Edward F. and Little, Simon J. and Starr, Philip A.},
  title   = {Analysis-rcs-data: Open-Source Toolbox for the Ingestion, Time-Alignment, and Visualization of Sense and Stimulation Data From the Medtronic Summit {RC}+{S} System},
  journal = {Frontiers in Human Neuroscience},
  volume  = {15},
  pages   = {714256},
  year    = {2021},
  doi     = {10.3389/fnhum.2021.714256}
}
```

---

## License

This package is released under the [MIT License](LICENSE).
