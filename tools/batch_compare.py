"""Batch MATLAB-vs-Python comparison over a large RC+S session collection.

For each Device folder: run MATLAB (lean HDF5 dump), run Python, compare
numeric columns + timing, append one JSON line to the report, delete the dump.
Re-running skips Device folders already present in the report.

Usage:
    python tools/batch_compare.py --root /path/to/session-parent --subjects SubjectA SubjectB
    python tools/batch_compare.py --root /path/to/session-parent --subjects SubjectA --matlab-lib /path/to/Analysis-rcs-data/code
    python tools/batch_compare.py --device /path/to/DeviceNPCXXXXX
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from analysis_rcs import RcsDevice

PKG_ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
DEFAULT_MATLAB_LIB = Path(
    os.environ.get("RCS_MATLAB_LIB") or PKG_ROOT / "Analysis-rcs-data-master" / "code"
)
DEFAULT_TMP = PKG_ROOT / "batch_tmp"
DEFAULT_REPORT = PKG_ROOT / "batch_reports" / "batch_compare.jsonl"

ATOL = 1e-6
STREAMS = {
    "TD": "time_domain",
    "Accel": "accel",
    "Power": "power",
    "FFT": "fft",
    "Adaptive": "adaptive",
}


def discover(root: Path, subjects: list[str]) -> list[tuple[str, str, Path]]:
    out: list[tuple[str, str, Path]] = []
    for subject in subjects:
        subj_dir = root / subject
        if not subj_dir.is_dir():
            print(f"WARNING: missing subject folder {subj_dir}")
            continue
        for session in sorted(p for p in subj_dir.iterdir() if p.is_dir()):
            for device in sorted(p for p in session.iterdir() if p.is_dir() and p.name.startswith("Device")):
                out.append((subject, session.name, device))
    return out


def run_matlab(device: Path, out_file: Path, timeout_s: int, matlab_lib: Path) -> tuple[float, str]:
    def esc(p: Path) -> str:
        return str(p).replace("\\", "/").replace("'", "''")

    cmd = (
        f"addpath('{esc(TOOLS)}'); "
        f"dump_matlab_lean('{esc(device)}','{esc(out_file)}','{esc(matlab_lib)}');"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["matlab", "-batch", cmd],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    wall = time.perf_counter() - t0
    tail = (proc.stdout or "")[-1500:] + (proc.stderr or "")[-1500:]
    return wall, tail if proc.returncode != 0 else ""


def _read_struct(f: h5py.File, name: str) -> dict[str, np.ndarray]:
    if name not in f:
        return {}
    grp = f[name]
    if not isinstance(grp, h5py.Group):
        return {}
    out: dict[str, np.ndarray] = {}
    for key in grp.keys():
        ds = grp[key]
        if not isinstance(ds, h5py.Dataset):
            continue
        if ds.attrs.get("MATLAB_empty", 0):
            out[key] = np.zeros((0,))
            continue
        arr = np.asarray(ds[()], dtype=float)
        # MATLAB column-major: stored transposed
        arr = arr.T
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        out[key] = arr
    return out


def load_matlab(out_file: Path) -> dict:
    with h5py.File(out_file, "r") as f:
        info_raw = _read_struct(f, "info")
        info: dict = {}
        for k, v in info_raw.items():
            if k == "errorMessage":
                continue
            info[k] = float(np.asarray(v).reshape(-1)[0]) if np.asarray(v).size else None
        if "info" in f and "errorMessage" in f["info"]:
            ds = f["info"]["errorMessage"]
            if not ds.attrs.get("MATLAB_empty", 0):
                info["errorMessage"] = "".join(chr(int(c)) for c in np.asarray(ds[()]).reshape(-1))
        data = {"info": info}
        if info.get("ok"):
            u = _read_struct_dataset(f, "Unified")
            data["Unified"] = u
            for s in list(STREAMS) + ["Comb"]:
                data[s] = _read_struct(f, s)
        return data


def _read_struct_dataset(f: h5py.File, name: str) -> np.ndarray:
    ds = f[name]
    if ds.attrs.get("MATLAB_empty", 0):
        return np.zeros((0,))
    return np.asarray(ds[()], dtype=float).reshape(-1)


def compare_arrays(py: np.ndarray, m: np.ndarray) -> dict:
    py = np.asarray(py, dtype=float)
    m = np.asarray(m, dtype=float)
    if py.shape != m.shape:
        return {"shape_match": False, "py_shape": list(py.shape), "m_shape": list(m.shape)}
    nan_py = np.isnan(py)
    nan_m = np.isnan(m)
    nan_mismatch = int(np.count_nonzero(nan_py != nan_m))
    both = ~nan_py & ~nan_m
    diff = np.abs(py[both] - m[both]) if both.any() else np.zeros(0)
    return {
        "shape_match": True,
        "max_abs": float(diff.max()) if diff.size else 0.0,
        "n_over_tol": int(np.count_nonzero(diff > ATOL)) + nan_mismatch,
        "nan_mismatch": nan_mismatch,
    }


def _py_numeric_columns(df) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for col in df.columns:
        series = df[col]
        if series.dtype == object:
            try:
                out[col] = np.vstack([np.asarray(v, dtype=float).reshape(-1) for v in series])
            except (TypeError, ValueError):
                pass
            continue
        if pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
            out[col] = series.to_numpy(dtype=float)
    return out


def compare_table(py_df, m_struct: dict) -> dict:
    m_rows = int(m_struct.get("nRows", np.array([0])).reshape(-1)[0]) if "nRows" in m_struct else 0
    py_rows = 0 if py_df is None else len(py_df)
    rep: dict = {"py_rows": py_rows, "m_rows": m_rows, "rows_match": py_rows == m_rows}
    if py_rows == 0 or m_rows == 0:
        return rep
    py_cols = _py_numeric_columns(py_df)
    cols: dict = {}
    missing_in_py: list[str] = []
    for name, m_arr in m_struct.items():
        if name == "nRows":
            continue
        if name not in py_cols:
            missing_in_py.append(name)
            continue
        cols[name] = compare_arrays(py_cols[name], m_arr)
    rep["columns"] = cols
    rep["missing_in_py"] = missing_in_py
    worst = [c.get("max_abs", np.inf) if c.get("shape_match") else np.inf for c in cols.values()]
    rep["max_abs"] = float(max(worst)) if worst else 0.0
    rep["n_over_tol"] = int(sum(c.get("n_over_tol", 0) for c in cols.values() if c.get("shape_match")))
    rep["all_shapes_match"] = all(c.get("shape_match") for c in cols.values())
    return rep


def run_python(device: Path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        result = RcsDevice(device).process()
        t_proc = time.perf_counter() - t0
        t1 = time.perf_counter()
        combined = None
        if result.unified_derived_times is not None:
            include = [
                name
                for name in ("time_domain", "accel", "power", "fft", "adaptive")
                if getattr(result, name) is not None and len(getattr(result, name)) > 0
            ]
            combined = result.combined_table(include=include)
        t_comb = time.perf_counter() - t1
    return result, combined, t_proc, t_comb


def compare_one(
    subject: str,
    session: str,
    device: Path,
    tmp: Path,
    timeout_s: int,
    matlab_lib: Path,
) -> dict:
    rec: dict = {
        "subject": subject,
        "session": session,
        "device": device.name,
        "device_path": str(device),
    }
    td = device / "RawDataTD.json"
    rec["td_json_mb"] = round(td.stat().st_size / 1e6, 3) if td.is_file() else 0.0

    tmp.mkdir(parents=True, exist_ok=True)
    out_file = tmp / f"{subject}_{session}_{device.name}.mat"
    try:
        wall, err_tail = run_matlab(device, out_file, timeout_s, matlab_lib)
        rec["matlab_wall_sec"] = round(wall, 3)
        if not out_file.is_file():
            rec["status"] = "matlab_no_output"
            rec["matlab_error"] = err_tail
            return rec
        rec["dump_mb"] = round(out_file.stat().st_size / 1e6, 3)
        m = load_matlab(out_file)
        info = m["info"]
        rec["matlab_process_sec"] = info.get("processElapsedSec")
        rec["matlab_combined_sec"] = info.get("combinedElapsedSec")
        if not info.get("ok"):
            rec["status"] = "matlab_error"
            rec["matlab_error"] = info.get("errorMessage", err_tail)
        # Python
        try:
            result, combined, t_proc, t_comb = run_python(device)
            rec["python_process_sec"] = round(t_proc, 4)
            rec["python_combined_sec"] = round(t_comb, 4)
        except Exception as exc:  # noqa: BLE001
            rec["status"] = "both_error" if not info.get("ok") else "python_error"
            rec["python_error"] = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            return rec
        if not info.get("ok"):
            rec["status"] = "matlab_error_python_ok"
            return rec

        # Compare
        unified_py = (
            np.zeros(0)
            if result.unified_derived_times is None
            else np.asarray(result.unified_derived_times, dtype=float).reshape(-1)
        )
        rec["unified"] = compare_arrays(unified_py, m["Unified"])
        streams: dict = {}
        for m_name, py_attr in STREAMS.items():
            streams[m_name] = compare_table(getattr(result, py_attr), m[m_name])
        streams["Comb"] = compare_table(combined, m["Comb"])
        rec["streams"] = streams

        rec["settings_counts"] = {
            "eventLog": [_len(result.event_log), info.get("nEventLog")],
            "stimSettings": [_len(result.stim_settings), info.get("nStimSettings")],
            "stimLog": [_len(result.stim_log_settings), info.get("nStimLog")],
            "detector": [_len(result.detector_settings), info.get("nDetector")],
            "adaptiveStim": [_len(result.adaptive_stim_settings), info.get("nAdaptiveStim")],
            "adaptiveEmbedded": [
                _len(result.adaptive_embedded_runs_stim_settings),
                info.get("nAdaptiveEmbedded"),
            ],
        }
        # MATLAB createEventLogTable iterates size(eventLog,1) over a 1xN struct
        # array, so it keeps only the first event; Python keeps all of them.
        ev_py, ev_m = rec["settings_counts"]["eventLog"]
        rec["eventLog_matlab_first_only_quirk"] = bool(ev_m is not None and int(ev_m) == 1 and ev_py > 1)
        # Same size(x,1)-over-1xN-cell pattern in createStimSettingsTable: only the
        # first StimLog record is processed by MATLAB.
        sl_py, sl_m = rec["settings_counts"]["stimLog"]
        rec["stimLog_matlab_first_only_quirk"] = bool(sl_m is not None and int(sl_m) == 1 and sl_py > 1)
        quirk_keys = {
            k for k in ("eventLog", "stimLog") if rec[f"{k}_matlab_first_only_quirk"]
        }
        settings_ok = all(
            (b is None) or (a == int(b))
            for key, (a, b) in rec["settings_counts"].items()
            if key not in quirk_keys
        )
        rec["settings_ok"] = settings_ok

        rows_ok = all(s["rows_match"] for s in streams.values())
        shapes_ok = all(s.get("all_shapes_match", True) for s in streams.values())
        unified_ok = rec["unified"].get("shape_match") and rec["unified"].get("n_over_tol", 1) == 0
        n_over = sum(s.get("n_over_tol", 0) for s in streams.values())
        rec["n_values_over_tol"] = int(n_over)
        if rows_ok and shapes_ok and unified_ok and n_over == 0 and settings_ok:
            rec["status"] = "exact"
        elif rows_ok and shapes_ok and unified_ok and settings_ok:
            rec["status"] = "near"
        else:
            rec["status"] = "mismatch"

        m_total = (rec.get("matlab_process_sec") or 0) + (rec.get("matlab_combined_sec") or 0)
        py_total = rec["python_process_sec"] + rec["python_combined_sec"]
        rec["matlab_total_sec"] = round(m_total, 4)
        rec["python_total_sec"] = round(py_total, 4)
        rec["speedup"] = round(m_total / py_total, 2) if py_total > 0 else None
        del result, combined, m
        return rec
    except subprocess.TimeoutExpired:
        rec["status"] = "matlab_timeout"
        return rec
    except Exception as exc:  # noqa: BLE001
        rec["status"] = "harness_error"
        rec["harness_error"] = traceback.format_exc()[-2000:]
        return rec
    finally:
        if out_file.exists():
            out_file.unlink()
        gc.collect()


def _len(df) -> int:
    return 0 if df is None else len(df)


def load_done(report: Path) -> set[str]:
    done: set[str] = set()
    if report.is_file():
        for line in report.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["device_path"])
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", help="Parent of subject folders (each contains Session*/DeviceNPC*)")
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--device", help="Single Device folder to compare (instead of --root and --subjects)")
    parser.add_argument(
        "--matlab-lib",
        default=str(DEFAULT_MATLAB_LIB),
        help="Path to MATLAB Analysis-rcs-data/code (default: $RCS_MATLAB_LIB)",
    )
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--tmp", default=str(DEFAULT_TMP))
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.device:
        if args.root or args.subjects:
            parser.error("--device cannot be combined with --root or --subjects")
        if not Path(args.device).is_dir():
            parser.error(f"Device folder not found: {args.device}")
    elif not (args.root and args.subjects):
        parser.error("provide either --device or both --root and --subjects")

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.tmp)
    done = load_done(report)
    if args.device:
        # Label the record with the parent folder names, as discover() does.
        device = Path(args.device).resolve()
        devices = [(device.parent.parent.name, device.parent.name, device)]
    else:
        devices = discover(Path(args.root), args.subjects)
    todo = [d for d in devices if str(d[2]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(devices)} device folders, {len(done)} already done, running {len(todo)}", flush=True)

    for i, (subject, session, device) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {subject}/{session}/{device.name} ...", flush=True)
        rec = compare_one(subject, session, device, tmp, args.timeout, Path(args.matlab_lib))
        with report.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"    status={rec.get('status')} td={rec.get('td_json_mb')}MB "
            f"matlab={rec.get('matlab_total_sec')}s python={rec.get('python_total_sec')}s "
            f"speedup={rec.get('speedup')} over_tol={rec.get('n_values_over_tol')}",
            flush=True,
        )

    if tmp.exists() and not any(tmp.iterdir()):
        shutil.rmtree(tmp, ignore_errors=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    sys.exit(main())
