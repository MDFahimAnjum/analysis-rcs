# Validation tools

These scripts compare `analysis_rcs` with the original MATLAB [Analysis-rcs-data](https://github.com/openmind-consortium/Analysis-rcs-data). All processing happens on your own machine.

| File | Purpose |
|---|---|
| `batch_compare.py` | Compare Python and MATLAB on your own Device folders |
| `run_testdataset_dumps.py` | Generate the MATLAB reference dumps for the benchtop tests |
| `dump_matlab_lean.m` | MATLAB side of `batch_compare.py` |
| `dump_matlab_intermediates.m` | MATLAB dump of processed streams and settings |
| `dump_matlab_analysis.m` | MATLAB dump of off-device power, Hann windows, and the debug table |

## Setup

You need:

- `analysis_rcs` installed (`pip install -e ".[dev]"` from the repository root).
- MATLAB with the `matlab` command on your `PATH`.
- A local copy of Analysis-rcs-data.

Both scripts look for the MATLAB code in this order: `--matlab-lib`, then the `RCS_MATLAB_LIB` environment variable, then `Analysis-rcs-data-master/code` in the repository root. Point it at the `code` folder inside Analysis-rcs-data.

Run the commands below from the repository root.

## Compare your own data with `batch_compare.py`

For one Device folder:

```text
python tools/batch_compare.py --device /path/to/SessionXXXXXXXX/DeviceNPCXXXXX --matlab-lib /path/to/Analysis-rcs-data/code
```

For many folders laid out as `<root>/<subject>/<session>/Device*`:

```text
python tools/batch_compare.py --root /path/to/data --subjects SubjectA SubjectB --matlab-lib /path/to/Analysis-rcs-data/code
```

Use either `--device` or both `--root` and `--subjects`. With `--device`, the report fills `session` and `subject` from the names of the two parent folders.

| Option | Default | Meaning |
|---|---|---|
| `--report` | `batch_reports/batch_compare.jsonl` | Output file, one JSON record per Device folder |
| `--tmp` | `batch_tmp/` | Scratch folder for the temporary MATLAB output |
| `--timeout` | `3600` | Seconds allowed for each MATLAB run |
| `--limit` | none | Maximum number of folders to run |

Re-running with the same `--report` skips every folder already recorded there, including folders that errored. To retry, use a new report file or delete those lines.

### What is compared

MATLAB runs `ProcessRCS(folder, 2, 0)` and `createCombinedTable`. Python runs `RcsDevice(folder).process()` and `combined_table()` with their defaults. The script compares:

- the unified time grid,
- row counts and numeric columns of the time-domain, accelerometer, power, FFT, adaptive, and combined tables,
- row counts of the event log and the stimulation, detector, and adaptive settings tables.

Values count as equal when their absolute difference is at most `1e-6`. A NaN on only one side counts as a difference. Text columns, `localTime`, and the contents of settings tables are outside this comparison. MATLAB columns with no numeric counterpart in Python are listed under `missing_in_py` and leave the status unchanged.

MATLAB often keeps only the first event log or stim log record, while Python keeps all of them. The report flags this as `eventLog_matlab_first_only_quirk` or `stimLog_matlab_first_only_quirk` and accepts that count difference.

### Statuses

| Status | Meaning |
|---|---|
| `exact` | Everything compared agrees within `1e-6`. |
| `near` | Row counts, column shapes, the unified time grid, and settings counts agree, but some values differ by more than `1e-6`. There is no upper limit on that difference, so check `n_values_over_tol` and each stream's `max_abs`. |
| `mismatch` | A row count, a column shape, the unified time grid, or a settings count differs. |
| `python_error` | MATLAB succeeded and Python raised an error (`python_error`). |
| `matlab_error_python_ok` | MATLAB raised an error (`matlab_error`) and Python succeeded. |
| `both_error` | Both MATLAB and Python raised an error. |
| `matlab_error` | Placeholder set when MATLAB fails. Finished records replace it with `matlab_error_python_ok` or `both_error`. |
| `matlab_no_output` | MATLAB exited without writing output. Check `matlab_error` and confirm that `--matlab-lib` points at the `code` folder. |
| `matlab_timeout` | MATLAB ran longer than `--timeout`. |
| `harness_error` | The comparison script itself failed, for example because `matlab` is not on `PATH` (`harness_error`). |

In each record, `streams` holds per-table and per-column results. `settings_counts` holds `[python, matlab]` pairs.

## Benchtop dumps with `run_testdataset_dumps.py`

The parity tests in `tests/` use the benchtop recordings in the `testDataSets` folder of Analysis-rcs-data.

1. Generate the MATLAB reference output:

   ```text
   python tools/run_testdataset_dumps.py --testdatasets /path/to/Analysis-rcs-data/testDataSets --matlab-lib /path/to/Analysis-rcs-data/code
   ```

   Output goes to `matlab_dumps/` in the repository root, or to `--dump-root`. Each dataset gets a folder such as `testDataSets_Benchtop_ToTestPowerCalc`, and that dataset also gets an `analysis/` subfolder. Add `--only 250Hz` to run a subset.

2. Tell pytest where the data is and run it. On macOS or Linux:

   ```text
   export RCS_TESTDATASETS=/path/to/Analysis-rcs-data/testDataSets
   pytest -q -rs
   ```

   In PowerShell:

   ```text
   $env:RCS_TESTDATASETS = "C:\path\to\Analysis-rcs-data\testDataSets"
   pytest -q -rs
   ```

   If you used `--dump-root`, set `RCS_MATLAB_DUMPS` to the same folder.

The script also reads `RCS_TESTDATASETS` and `RCS_MATLAB_DUMPS`, so you can set those first and run it without arguments.

## Before sharing a report

> **Warning:** reports contain folder paths. `device_path`, `subject`, `session`, and `device` record your folder names, which often include subject IDs, device serial numbers, and session timestamps. Error messages and tracebacks can repeat those paths. Redact all of these fields before sharing a report.

`dump_info.txt` and `analysis_dump_info.txt` in the benchtop dumps also record the full path of the source folder.

## Reporting an issue

Please include:

- The `analysis_rcs` version or commit, and the Analysis-rcs-data commit.
- Your operating system and the versions of Python, numpy, pandas, and MATLAB.
- The command you ran.
- The redacted report record, keeping `status`, `n_values_over_tol`, `unified`, `streams`, `settings_counts`, and any error text.
- For a failing test, the output of `pytest -q -rs`.
- A short description of the recording: which streams it has, the sample rate, and anything unusual such as long gaps or settings changes.

Do not attach recordings to a public issue.
