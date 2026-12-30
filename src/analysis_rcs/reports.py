"""RCS report tables (MATLAB rcsPlotter report* without printing or .mat)."""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

POWER_BAND_COLUMNS = [
    "band",
    "td_channel",
    "channel_label",
    "band_hz",
    "ld0_input",
    "ld1_input",
]
EVENT_COLUMNS = [
    "localTime",
    "SessionId",
    "HostUnixTime",
    "EventName",
    "EventType",
    "EventSubType",
    "UnixOnsetTime",
    "UnixOffsetTime",
]
_BATTERY_EVENT_TYPES = {
    "CTMLeftBatteryLevel",
    "CTMRightBatteryLevel",
    "INSRightBatteryLevel",
    "INSLeftBatteryLevel",
}
_INFO_EVENT_SUBSTR = ("PatientID", "LeadLocation", "ImplantedLeads", "InsImplantLocation")
_STIM_DROP = ("GroupA", "GroupB", "GroupC", "GroupD", "therapyStatus", "HostUnixTime")
_STIM_EMPTY_COLUMNS = [
    "localTime",
    "activeGroup",
    "therapyStatusDescription",
    "stimParams_prog1",
    "stimParams_prog2",
    "stimParams_prog3",
    "stimParams_prog4",
    "updatedParameters",
]
_QUALITY_SUMMARY_COLUMNS = [
    "channel",
    "sample_rate",
    "recording_duration_s",
    "data_duration_s",
    "fraction_captured",
    "n_segments",
    "segment_mean_s",
    "segment_median_s",
    "n_gaps",
    "gap_mean_s",
    "gap_median_s",
    "gap_max_s",
    "n_gaps_over_threshold",
    "gap_threshold_s",
]
_RUN_COLUMNS = ["start_time", "end_time", "duration_s"]
_GAP_COLUMNS = ["start_time", "end_time", "duration_s", "over_threshold"]
_SESSION_INDEX_COLUMNS = [
    "device_folder",
    "subject_id",
    "target",
    "start_time",
    "end_time",
    "duration_s",
    "n_time_domain",
]


def _utc_offset(meta: Any) -> float:
    if meta is None:
        return 0.0
    if isinstance(meta, dict):
        return float(meta.get("UTCoffset", 0) or 0)
    return float(getattr(meta, "UTCoffset", 0) or 0)


def _unix_ms_to_local(unix_ms: Any, utc_offset_h: float) -> pd.DatetimeIndex:
    values = np.asarray(unix_ms, dtype=float).reshape(-1)
    local = pd.to_datetime(values / 1000.0, unit="s", utc=True)
    if utc_offset_h:
        local = local + pd.to_timedelta(float(utc_offset_h), unit="h")
    return local.tz_convert(None)


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, pd.Series):
        return value.to_dict()
    return dict(value)


def _last_row(frame: Any) -> Optional[pd.Series]:
    if not isinstance(frame, pd.DataFrame) or len(frame) == 0:
        return None
    return frame.iloc[-1]


def _channel_label(raw: Any) -> str:
    text = "" if raw is None else str(raw)
    idx = text.find("LFP")
    if idx < 0:
        return text
    return text[:idx]


def _ld_mask(code: Any, n_bands: int) -> list[bool]:
    if code is None:
        return [False] * n_bands
    flipped = str(code)[::-1]
    return [(flipped[i] == "1" if i < len(flipped) else False) for i in range(n_bands)]


def report_power_bands(result) -> pd.DataFrame:
    """Last power-settings row: 8 bands, TD channel labels, LD0/LD1 inputs."""
    empty = pd.DataFrame(columns=POWER_BAND_COLUMNS)
    power_row = _last_row(getattr(result, "power_settings", None))
    if power_row is None:
        return empty
    bands = _as_dict(power_row.get("powerBands") if "powerBands" in power_row.index else None)
    hz = list(bands.get("powerBandsInHz") or [])
    if not hz:
        return empty
    td_row = _last_row(getattr(result, "time_domain_settings", None))
    det_row = _last_row(getattr(result, "detector_settings", None))
    ld0 = _as_dict(det_row["Ld0"]) if det_row is not None and "Ld0" in det_row.index else {}
    ld1 = _as_dict(det_row["Ld1"]) if det_row is not None and "Ld1" in det_row.index else {}
    ld0_bits = _ld_mask(ld0.get("detectionInputs_BinaryCode"), len(hz))
    ld1_bits = _ld_mask(ld1.get("detectionInputs_BinaryCode"), len(hz))
    rows = []
    for i, band_hz in enumerate(hz):
        band = i + 1
        td_channel = (band + 1) // 2
        chan_raw = None
        if td_row is not None:
            col = f"chan{td_channel}"
            if col in td_row.index:
                val = td_row[col]
                if isinstance(val, (list, tuple, np.ndarray)):
                    chan_raw = val[0] if len(val) else None
                else:
                    chan_raw = val
        rows.append(
            {
                "band": band,
                "td_channel": td_channel,
                "channel_label": _channel_label(chan_raw),
                "band_hz": band_hz,
                "ld0_input": ld0_bits[i],
                "ld1_input": ld1_bits[i],
            }
        )
    return pd.DataFrame(rows, columns=POWER_BAND_COLUMNS)


def _is_info_event(event_type: Any) -> bool:
    text = "" if event_type is None or (isinstance(event_type, float) and np.isnan(event_type)) else str(event_type)
    return any(part in text for part in _INFO_EVENT_SUBSTR)


def report_events(result) -> pd.DataFrame:
    """Event log without battery / implant-info rows; ``localTime`` from onset."""
    empty = pd.DataFrame(columns=EVENT_COLUMNS)
    events = getattr(result, "event_log", None)
    if not isinstance(events, pd.DataFrame) or len(events) == 0:
        return empty
    frame = events.copy()
    types = frame["EventType"] if "EventType" in frame.columns else pd.Series([None] * len(frame))
    keep = ~types.isin(_BATTERY_EVENT_TYPES) & ~types.map(_is_info_event)
    frame = frame.loc[keep].copy()
    utc = _utc_offset(getattr(result, "meta_data", None))
    if "UnixOnsetTime" in frame.columns:
        local = _unix_ms_to_local(frame["UnixOnsetTime"].to_numpy(), utc)
    else:
        local = _unix_ms_to_local(np.full(len(frame), np.nan), utc)
    frame.insert(0, "localTime", pd.DatetimeIndex(local))
    return frame.reset_index(drop=True)


def report_stim_settings(result) -> pd.DataFrame:
    """Stim log with ``localTime``; drops Group A–D blobs and ``therapyStatus``."""
    empty = pd.DataFrame(columns=_STIM_EMPTY_COLUMNS)
    stim = getattr(result, "stim_log_settings", None)
    if not isinstance(stim, pd.DataFrame) or len(stim) == 0:
        return empty
    frame = stim.copy()
    utc = _utc_offset(getattr(result, "meta_data", None))
    if "HostUnixTime" in frame.columns:
        local = _unix_ms_to_local(frame["HostUnixTime"].to_numpy(), utc)
        frame.insert(0, "localTime", pd.DatetimeIndex(local))
    else:
        frame.insert(0, "localTime", pd.NaT)
    drop = [c for c in _STIM_DROP if c in frame.columns]
    return frame.drop(columns=drop).reset_index(drop=True)


def _run_bounds(is_nan: np.ndarray, *, want_nan: bool) -> tuple[np.ndarray, np.ndarray]:
    n = int(is_nan.size)
    if n == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    diff = np.diff(is_nan.astype(np.int8))
    if want_nan:
        start = np.flatnonzero(diff == 1) + 1
        end = np.flatnonzero(diff == -1) + 1
        if bool(is_nan[0]):
            start = np.concatenate([[0], start])
        if bool(is_nan[-1]):
            end = np.concatenate([end, [n - 1]])
    else:
        start = np.flatnonzero(diff == -1) + 1
        end = np.flatnonzero(diff == 1) + 1
        if not bool(is_nan[0]):
            start = np.concatenate([[0], start])
        if not bool(is_nan[-1]):
            end = np.concatenate([end, [n - 1]])
    return start.astype(int), end.astype(int)


def _runs_frame(
    start: np.ndarray,
    end: np.ndarray,
    local: pd.DatetimeIndex,
    derived_ms: np.ndarray,
    *,
    extra_over: bool = False,
    threshold_s: float = 6.0,
) -> pd.DataFrame:
    if start.size == 0:
        cols = _GAP_COLUMNS if extra_over else _RUN_COLUMNS
        return pd.DataFrame(columns=cols)
    duration_s = (derived_ms[end] - derived_ms[start]) / 1000.0
    data: dict[str, Any] = {
        "start_time": local[start],
        "end_time": local[end],
        "duration_s": duration_s,
    }
    if extra_over:
        data["over_threshold"] = duration_s > float(threshold_s)
        return pd.DataFrame(data, columns=_GAP_COLUMNS)
    return pd.DataFrame(data, columns=_RUN_COLUMNS)


def _empty_quality(channel: int, threshold_s: float, sample_rate: Any = np.nan) -> dict[str, pd.DataFrame]:
    summary = pd.DataFrame(
        [
            {
                "channel": channel,
                "sample_rate": sample_rate,
                "recording_duration_s": 0.0,
                "data_duration_s": 0.0,
                "fraction_captured": 0.0,
                "n_segments": 0,
                "segment_mean_s": np.nan,
                "segment_median_s": np.nan,
                "n_gaps": 0,
                "gap_mean_s": np.nan,
                "gap_median_s": np.nan,
                "gap_max_s": np.nan,
                "n_gaps_over_threshold": 0,
                "gap_threshold_s": float(threshold_s),
            }
        ],
        columns=_QUALITY_SUMMARY_COLUMNS,
    )
    return {
        "summary": summary,
        "segments": pd.DataFrame(columns=_RUN_COLUMNS),
        "gaps": pd.DataFrame(columns=_GAP_COLUMNS),
    }


def report_data_quality(
    result,
    channel: int = 1,
    *,
    gap_threshold_s: float = 6.0,
) -> dict[str, pd.DataFrame]:
    """TD packet-gap QC on ``key{channel-1}`` (not the combined grid)."""
    if channel not in (1, 2, 3, 4):
        raise ValueError("channel must be an integer between 1-4")
    td = getattr(result, "time_domain", None)
    if not isinstance(td, pd.DataFrame) or len(td) == 0:
        return _empty_quality(channel, gap_threshold_s)
    col = f"key{channel - 1}"
    if col not in td.columns:
        return _empty_quality(channel, gap_threshold_s)
    y = pd.to_numeric(td[col], errors="coerce").to_numpy(dtype=float)
    if "samplerate" in td.columns:
        rates = pd.to_numeric(td["samplerate"], errors="coerce").to_numpy(dtype=float)
        finite_rates = np.unique(rates[np.isfinite(rates)])
        if finite_rates.size > 1:
            raise ValueError("can only perform psd anlaysis on data in which sample rate is the same")
        sample_rate = float(finite_rates[0]) if finite_rates.size == 1 else np.nan
    else:
        sample_rate = np.nan
    if not np.isfinite(y).any():
        return _empty_quality(channel, gap_threshold_s, sample_rate=sample_rate)

    derived = pd.to_numeric(td["DerivedTime"], errors="coerce").to_numpy(dtype=float)
    utc = _utc_offset(getattr(result, "meta_data", None))
    local = _unix_ms_to_local(derived, utc)
    is_nan = ~np.isfinite(y)
    seg_start, seg_end = _run_bounds(is_nan, want_nan=False)
    gap_start, gap_end = _run_bounds(is_nan, want_nan=True)
    segments = _runs_frame(seg_start, seg_end, local, derived)
    gaps = _runs_frame(
        gap_start,
        gap_end,
        local,
        derived,
        extra_over=True,
        threshold_s=gap_threshold_s,
    )
    rec_s = float((derived[-1] - derived[0]) / 1000.0) if derived.size else 0.0
    data_s = float(segments["duration_s"].sum()) if len(segments) else 0.0
    frac = (data_s / rec_s) if rec_s else 0.0
    gap_dur = gaps["duration_s"].to_numpy(dtype=float) if len(gaps) else np.array([], dtype=float)
    seg_dur = segments["duration_s"].to_numpy(dtype=float) if len(segments) else np.array([], dtype=float)
    summary = pd.DataFrame(
        [
            {
                "channel": int(channel),
                "sample_rate": sample_rate,
                "recording_duration_s": rec_s,
                "data_duration_s": data_s,
                "fraction_captured": frac,
                "n_segments": int(len(segments)),
                "segment_mean_s": float(np.mean(seg_dur)) if seg_dur.size else np.nan,
                "segment_median_s": float(np.median(seg_dur)) if seg_dur.size else np.nan,
                "n_gaps": int(len(gaps)),
                "gap_mean_s": float(np.mean(gap_dur)) if gap_dur.size else np.nan,
                "gap_median_s": float(np.median(gap_dur)) if gap_dur.size else np.nan,
                "gap_max_s": float(np.max(gap_dur)) if gap_dur.size else np.nan,
                "n_gaps_over_threshold": int(gaps["over_threshold"].sum()) if len(gaps) else 0,
                "gap_threshold_s": float(gap_threshold_s),
            }
        ],
        columns=_QUALITY_SUMMARY_COLUMNS,
    )
    return {"summary": summary, "segments": segments, "gaps": gaps}


def _lead_target_string(meta: Any) -> str:
    if meta is None:
        return ""
    if isinstance(meta, dict):
        leads = meta.get("leadTargets")
    else:
        leads = getattr(meta, "leadTargets", None)
    if leads is None:
        return ""
    if isinstance(leads, (list, tuple, np.ndarray)):
        return "".join(map(str, leads))
    return str(leads)


def _subject_id(meta: Any) -> Any:
    if meta is None:
        return None
    if isinstance(meta, dict):
        return meta.get("subjectID")
    return getattr(meta, "subjectID", None)


def _span_from_result(result) -> tuple[Any, Any, float]:
    utc = _utc_offset(getattr(result, "meta_data", None))
    times = getattr(result, "unified_derived_times", None)
    if times is None or np.size(times) == 0:
        td = getattr(result, "time_domain", None)
        if not isinstance(td, pd.DataFrame) or "DerivedTime" not in td.columns or len(td) == 0:
            return pd.NaT, pd.NaT, np.nan
        times = td["DerivedTime"].to_numpy()
    times = np.asarray(times, dtype=float).reshape(-1)
    local = _unix_ms_to_local(times, utc)
    duration_s = float((times[-1] - times[0]) / 1000.0)
    return local[0], local[-1], duration_s


def session_index(results: Sequence) -> pd.DataFrame:
    """Catalog rows for already-processed Device folders (no ``process()``)."""
    rows = []
    for result in results:
        td = getattr(result, "time_domain", None)
        n_td = len(td) if isinstance(td, pd.DataFrame) else 0
        start, end, duration_s = _span_from_result(result)
        meta = getattr(result, "meta_data", None)
        rows.append(
            {
                "device_folder": getattr(result, "device_folder", None),
                "subject_id": _subject_id(meta),
                "target": _lead_target_string(meta),
                "start_time": start,
                "end_time": end,
                "duration_s": duration_s,
                "n_time_domain": n_td,
            }
        )
    if not rows:
        return pd.DataFrame(columns=_SESSION_INDEX_COLUMNS)
    return pd.DataFrame(rows, columns=_SESSION_INDEX_COLUMNS)
