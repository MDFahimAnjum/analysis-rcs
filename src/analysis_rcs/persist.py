"""Save / load ``RcsProcessedData`` as parquet+JSON or a single HDF5 file."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Union

import numpy as np
import pandas as pd

FORMAT_VERSION = 1
STREAM_NAMES = ("time_domain", "accel", "power", "fft", "adaptive")
SETTINGS_NAMES = (
    "time_domain_settings",
    "power_settings",
    "fft_settings",
    "event_log",
    "stim_settings",
    "stim_log_settings",
    "detector_settings",
    "adaptive_stim_settings",
    "adaptive_embedded_runs_stim_settings",
)
META_JSON_NAMES = ("meta_data", "stim_meta_data", "version_info")
ALL_TABLE_NAMES = (
    *STREAM_NAMES,
    "unified_derived_times",
    "combined",
    *SETTINGS_NAMES,
    *META_JSON_NAMES,
    "timing_debug",
    "power_from_td",
    "combined_debug",
)

IncludeSpec = Union[None, Sequence[str], Mapping[str, Any]]


def default_stream_include(result) -> list[str]:
    names: list[str] = []
    for name in STREAM_NAMES:
        frame = getattr(result, name, None)
        if frame is not None and len(frame) > 0:
            names.append(name)
    return names


def _is_present_frame(obj: Any) -> bool:
    return obj is not None and isinstance(obj, pd.DataFrame) and len(obj) > 0


def _is_present_meta(obj: Any) -> bool:
    if obj is None:
        return False
    if isinstance(obj, pd.DataFrame):
        return len(obj) > 0
    if isinstance(obj, dict):
        return bool(obj)
    if isinstance(obj, (list, tuple)):
        return len(obj) > 0
    return True


def available_names(result) -> list[str]:
    names: list[str] = []
    for name in STREAM_NAMES:
        if _is_present_frame(getattr(result, name, None)):
            names.append(name)
    if result.unified_derived_times is not None and np.size(result.unified_derived_times) > 0:
        names.append("unified_derived_times")
    if result.unified_derived_times is not None and default_stream_include(result):
        names.append("combined")
    for name in SETTINGS_NAMES:
        if _is_present_frame(getattr(result, name, None)):
            names.append(name)
    for name in META_JSON_NAMES:
        if _is_present_meta(getattr(result, name, None)):
            names.append(name)
    if result.timing_debug:
        names.append("timing_debug")
    if _is_present_frame(getattr(result, "power_from_td", None)):
        names.append("power_from_td")
    return names


def parse_include(include: IncludeSpec, result) -> tuple[list[str], dict[str, list[str] | None]]:
    """Return (table names to write, optional column subsets per stream)."""
    if include is None:
        return available_names(result), {}

    if isinstance(include, Mapping):
        names: list[str] = []
        columns: dict[str, list[str] | None] = {}
        for key, spec in include.items():
            if spec is False or spec is None:
                continue
            names.append(str(key))
            if spec is True:
                columns[str(key)] = None
            elif isinstance(spec, str):
                columns[str(key)] = [spec]
            else:
                columns[str(key)] = list(spec)
        return names, columns

    names = [str(n) for n in include]
    return names, {}


def resolve_output_path(
    format: str,
    path: Union[str, Path, None],
    device_folder: str,
) -> Path:
    name = Path(device_folder).name or "rcs_device"
    fmt = format.lower()
    if path is None:
        out_root = Path.cwd() / "Output"
        if fmt == "parquet":
            return out_root / name
        if fmt == "hdf5":
            return out_root / f"{name}.h5"
        raise ValueError(f"Unknown format: {format}")
    dest = Path(path)
    if fmt == "hdf5" and dest.suffix.lower() in {".h5", ".hdf5"}:
        return dest
    if fmt == "hdf5" and dest.suffix == "":
        dest.mkdir(parents=True, exist_ok=True)
        return dest / f"{name}.h5"
    return dest


def _jsonable(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return str(obj)


def _meta_to_json(obj: Any) -> Any:
    if isinstance(obj, pd.DataFrame):
        return json.loads(obj.to_json(orient="records", date_format="iso"))
    return _jsonable(obj)


def _prepare_dataframe(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    out = df.copy()
    if columns is not None:
        missing = [c for c in columns if c not in out.columns]
        if missing:
            raise KeyError(f"Requested columns not in table: {missing}")
        out = out.loc[:, columns]
    return _flatten_object_columns(out)


def _flatten_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in list(out.columns):
        series = out[col]
        if series.dtype != object:
            continue
        if col == "localTime" or pd.api.types.is_datetime64_any_dtype(series):
            continue
        sample = next((v for v in series if v is not None and not (isinstance(v, float) and np.isnan(v))), None)
        if sample is None:
            continue
        if isinstance(sample, dict):
            out[col] = series.map(
                lambda v: json.dumps(_jsonable(v))
                if v is not None and not (isinstance(v, float) and np.isnan(v))
                else None
            )
            continue
        if isinstance(sample, (list, tuple, np.ndarray)):
            arrs = []
            ok = True
            width = None
            for v in series:
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    arrs.append(None)
                    continue
                if isinstance(v, dict):
                    ok = False
                    break
                a = np.asarray(v, dtype=object)
                if a.dtype == object and any(isinstance(x, dict) for x in np.atleast_1d(a)):
                    ok = False
                    break
                try:
                    a = np.asarray(v, dtype=float).reshape(-1)
                except (TypeError, ValueError):
                    ok = False
                    break
                if width is None:
                    width = a.size
                if a.size != width:
                    ok = False
                    break
                arrs.append(a)
            if ok and width:
                data = np.full((len(series), width), np.nan)
                for i, a in enumerate(arrs):
                    if a is not None:
                        data[i, :] = a
                out = out.drop(columns=[col])
                for j in range(width):
                    out[f"{col}_{j}"] = data[:, j]
                continue
        if isinstance(sample, (dict, list, tuple, np.ndarray)):
            out[col] = series.map(
                lambda v: json.dumps(_jsonable(v))
                if v is not None and not (isinstance(v, float) and np.isnan(v))
                else None
            )
    return out


def _unified_frame(result) -> pd.DataFrame:
    arr = np.asarray(result.unified_derived_times, dtype=float).reshape(-1)
    return pd.DataFrame({"DerivedTime": arr})


def collect_tables(
    result,
    names: Sequence[str],
    columns: Mapping[str, list[str] | None],
) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    stream_subset = [n for n in names if n in STREAM_NAMES]
    for name in names:
        col_sel = columns.get(name)
        if name in STREAM_NAMES:
            frame = getattr(result, name)
            if not _is_present_frame(frame):
                continue
            tables[name] = _prepare_dataframe(frame, col_sel)
        elif name == "unified_derived_times":
            if result.unified_derived_times is None:
                continue
            tables[name] = _unified_frame(result)
        elif name == "combined":
            include_streams = stream_subset or default_stream_include(result)
            combined = result.combined_table(include=include_streams or None)
            tables[name] = _prepare_dataframe(combined, col_sel)
        elif name in SETTINGS_NAMES:
            frame = getattr(result, name, None)
            if not _is_present_frame(frame):
                continue
            tables[name] = _prepare_dataframe(frame, col_sel)
        elif name in META_JSON_NAMES:
            continue
        elif name == "timing_debug":
            debug = result.timing_debug or {}
            for key, frame in debug.items():
                if _is_present_frame(frame):
                    tables[f"timing_debug/{key}"] = _prepare_dataframe(frame)
        elif name == "power_from_td":
            frame = getattr(result, "power_from_td", None)
            if not _is_present_frame(frame):
                frame, _ = result.get_power_from_time_domain(calculation_type=1)
            if _is_present_frame(frame):
                tables[name] = _prepare_dataframe(frame, col_sel)
        elif name == "combined_debug":
            frame = result.combined_table_debug()
            tables[name] = _prepare_dataframe(frame, col_sel)
        else:
            raise ValueError(f"Unknown include name: {name!r}")
    return tables


def collect_json_sidecars(result, names: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in names:
        if name in META_JSON_NAMES:
            obj = getattr(result, name, None)
            if _is_present_meta(obj):
                out[name] = _meta_to_json(obj)
    return out


def save_result(
    result,
    *,
    format: str = "parquet",
    path: Union[str, Path, None] = None,
    include: IncludeSpec = None,
) -> Path:
    fmt = format.lower()
    if fmt not in {"parquet", "hdf5"}:
        raise ValueError("format must be 'parquet' or 'hdf5'")
    names, columns = parse_include(include, result)
    dest = resolve_output_path(fmt, path, result.device_folder)
    tables = collect_tables(result, names, columns)
    sidecars = collect_json_sidecars(result, names)
    manifest = {
        "format_version": FORMAT_VERSION,
        "format": fmt,
        "device_folder": result.device_folder,
        "include": names,
        "columns": {k: v for k, v in columns.items() if v is not None},
        "tables": sorted(tables.keys()),
        "json": sorted(sidecars.keys()),
    }
    if fmt == "parquet":
        _write_parquet(dest, tables, sidecars, manifest)
    else:
        _write_hdf5(dest, tables, sidecars, manifest)
    return dest


def _write_parquet(
    dest: Path,
    tables: Mapping[str, pd.DataFrame],
    sidecars: Mapping[str, Any],
    manifest: dict[str, Any],
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        file_path = dest / f"{name}.parquet"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(file_path, index=False)
    for name, payload in sidecars.items():
        (dest / f"{name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_hdf5(
    dest: Path,
    tables: Mapping[str, pd.DataFrame],
    sidecars: Mapping[str, Any],
    manifest: dict[str, Any],
) -> None:
    import h5py

    dest.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dest, "w") as h5:
        h5.attrs["manifest"] = json.dumps(manifest)
        h5.attrs["format_version"] = FORMAT_VERSION
        for name, payload in sidecars.items():
            h5.attrs[name] = json.dumps(payload)
        for name, frame in tables.items():
            group = h5.require_group(name)
            _frame_to_h5(group, frame)


def _frame_to_h5(group, frame: pd.DataFrame) -> None:
    import h5py

    group.attrs["columns"] = json.dumps(list(frame.columns))
    group.attrs["index_length"] = int(len(frame))
    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_datetime64_any_dtype(series) or col == "localTime":
            converted = pd.to_datetime(series, errors="coerce")
            vals = converted.to_numpy(dtype="datetime64[ns]").astype("int64")
            dset = group.create_dataset(col, data=vals, compression="gzip")
            dset.attrs["kind"] = "datetime64[ns]"
            continue
        if pd.api.types.is_bool_dtype(series):
            group.create_dataset(col, data=series.to_numpy(dtype=bool), compression="gzip")
            continue
        if pd.api.types.is_numeric_dtype(series):
            group.create_dataset(col, data=series.to_numpy(dtype=float), compression="gzip")
            continue
        encoded = [
            "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in series.tolist()
        ]
        dset = group.create_dataset(
            col,
            data=np.array(encoded, dtype=h5py.string_dtype(encoding="utf-8")),
        )
        dset.attrs["kind"] = "string"


def load_result(path: Union[str, Path]):
    from analysis_rcs.models import RcsProcessedData

    dest = Path(path)
    if dest.is_dir():
        return _load_parquet(dest)
    if dest.suffix.lower() in {".h5", ".hdf5"}:
        return _load_hdf5(dest)
    if (dest / "manifest.json").is_file():
        return _load_parquet(dest)
    raise FileNotFoundError(f"No analysis_rcs cache at {dest}")


def _assign_loaded(kwargs: dict[str, Any], name: str, frame: pd.DataFrame) -> None:
    if name.startswith("timing_debug/"):
        key = name.split("/", 1)[1]
        debug = kwargs.setdefault("timing_debug", {})
        debug[key] = frame
        return
    kwargs[name] = frame


def _load_parquet(dest: Path) -> Any:
    from analysis_rcs.models import RcsProcessedData

    manifest_path = dest / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {dest}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    kwargs: dict[str, Any] = {"device_folder": manifest.get("device_folder", str(dest))}
    for rel in manifest.get("tables", []):
        file_path = dest / f"{rel}.parquet"
        if not file_path.is_file():
            continue
        frame = pd.read_parquet(file_path)
        if rel == "unified_derived_times":
            kwargs["unified_derived_times"] = frame["DerivedTime"].to_numpy(dtype=float)
        elif rel == "combined":
            kwargs.setdefault("extras", {})["combined"] = frame
        elif rel == "combined_debug":
            kwargs.setdefault("extras", {})["combined_debug"] = frame
        else:
            _assign_loaded(kwargs, rel, frame)
    for name in META_JSON_NAMES:
        json_path = dest / f"{name}.json"
        if json_path.is_file():
            kwargs[name] = json.loads(json_path.read_text(encoding="utf-8"))
    return RcsProcessedData(**kwargs)


def _h5_to_frame(group) -> pd.DataFrame:
    columns = json.loads(group.attrs["columns"])
    data: dict[str, Any] = {}
    n = int(group.attrs["index_length"])
    for col in columns:
        dset = group[col]
        kind = dset.attrs.get("kind", "")
        if isinstance(kind, bytes):
            kind = kind.decode()
        if kind == "datetime64[ns]":
            data[col] = pd.to_datetime(np.asarray(dset[...], dtype="int64"), unit="ns")
        elif kind == "string":
            raw = dset[...]
            data[col] = [
                v.decode("utf-8") if isinstance(v, bytes) else (None if v == "" else str(v)) for v in raw
            ]
        else:
            arr = np.asarray(dset[...])
            if arr.shape == (n,):
                data[col] = arr
            else:
                data[col] = arr
    return pd.DataFrame(data)


def _load_hdf5(dest: Path) -> Any:
    import h5py

    from analysis_rcs.models import RcsProcessedData

    kwargs: dict[str, Any] = {"device_folder": str(dest)}
    with h5py.File(dest, "r") as h5:
        if "manifest" in h5.attrs:
            manifest = json.loads(h5.attrs["manifest"])
            kwargs["device_folder"] = manifest.get("device_folder", str(dest))
        for name in META_JSON_NAMES:
            if name in h5.attrs:
                kwargs[name] = json.loads(h5.attrs[name])
        for name in h5.keys():
            obj = h5[name]
            if name == "timing_debug":
                debug: dict[str, pd.DataFrame] = {}
                for key in obj.keys():
                    debug[key] = _h5_to_frame(obj[key])
                kwargs["timing_debug"] = debug
                continue
            if not isinstance(obj, h5py.Group) or "columns" not in obj.attrs:
                continue
            frame = _h5_to_frame(obj)
            if name == "unified_derived_times":
                kwargs["unified_derived_times"] = frame["DerivedTime"].to_numpy(dtype=float)
            elif name == "combined":
                kwargs.setdefault("extras", {})["combined"] = frame
            elif name == "combined_debug":
                kwargs.setdefault("extras", {})["combined_debug"] = frame
            else:
                kwargs[name] = frame
    return RcsProcessedData(**kwargs)
