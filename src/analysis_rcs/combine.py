from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


def _stream_type(columns: Sequence[str]) -> int:
    if "key0" in columns:
        return 1
    if "XSamples" in columns:
        return 2
    if "Band1" in columns:
        return 3
    if "FftOutput" in columns:
        return 4
    if "CurrentAdaptiveState" in columns:
        return 5
    raise ValueError(f"Unable to determine stream type from columns: {list(columns)}")


def _ismember_indices(values: np.ndarray, universe: np.ndarray) -> np.ndarray:
    """MATLAB ismember(values, universe) location (0-based, -1 if missing).

    Exact match on sorted universe via searchsorted (same as ismember for unique times).
    """
    universe = np.asarray(universe, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(universe, kind="mergesort")
    sorted_u = universe[order]
    pos = np.searchsorted(sorted_u, values)
    pos = np.clip(pos, 0, len(sorted_u) - 1)
    hit = sorted_u[pos] == values
    out = np.full(len(values), -1, dtype=int)
    out[hit] = order[pos[hit]]
    return out


def create_combined_table(
    data_streams: Sequence[pd.DataFrame | None],
    unified_derived_times: np.ndarray,
    meta_data: Any = None,
) -> pd.DataFrame:
    """Port of createCombinedTable.m for TD / Accel / Power / FFT / Adaptive."""
    first_times: list[float] = []
    last_times: list[float] = []
    for stream in data_streams:
        if stream is None or len(stream) == 0:
            continue
        cols = stream.columns
        if "DerivedTime" in cols:
            first_times.append(float(stream["DerivedTime"].iloc[0]))
            last_times.append(float(stream["DerivedTime"].iloc[-1]))
        elif "newDerivedTime" in cols:
            first_times.append(float(stream["newDerivedTime"].iloc[0]))
            last_times.append(float(stream["newDerivedTime"].iloc[-1]))

    unified = np.asarray(unified_derived_times, dtype=float).reshape(-1)
    if first_times:
        unified = unified[(unified >= min(first_times)) & (unified <= max(last_times))]

    combined = pd.DataFrame({"DerivedTime": unified})
    num_rows = len(combined)

    for stream in data_streams:
        if stream is None or len(stream) == 0:
            continue
        current = stream
        stream_type = _stream_type(current.columns)
        times = current["DerivedTime"].to_numpy() if stream_type == 1 else current["newDerivedTime"].to_numpy()
        select_indices = _ismember_indices(times, combined["DerivedTime"].to_numpy())
        valid = select_indices >= 0
        select_indices = select_indices[valid]
        current_valid = current.iloc[np.flatnonzero(valid)]

        if stream_type == 1:
            for src, dst in [
                ("key0", "TD_key0"),
                ("key1", "TD_key1"),
                ("key2", "TD_key2"),
                ("key3", "TD_key3"),
                ("samplerate", "TD_samplerate"),
            ]:
                combined[dst] = np.full(num_rows, np.nan)
                combined.loc[select_indices, dst] = current_valid[src].to_numpy()
        elif stream_type == 2:
            for src, dst in [
                ("XSamples", "Accel_XSamples"),
                ("YSamples", "Accel_YSamples"),
                ("ZSamples", "Accel_ZSamples"),
                ("samplerate", "Accel_samplerate"),
            ]:
                combined[dst] = np.full(num_rows, np.nan)
                combined.loc[select_indices, dst] = current_valid[src].to_numpy()
        elif stream_type == 3:
            combined["Power_ExternalValuesMask"] = pd.Series([np.nan] * num_rows, dtype=object)
            combined["Power_FftSize"] = np.full(num_rows, np.nan)
            combined["Power_IsPowerChannelOverrange"] = np.full(num_rows, np.nan)
            combined["Power_ValidDataMask"] = pd.Series([np.nan] * num_rows, dtype=object)
            for b in range(1, 9):
                combined[f"Power_Band{b}"] = np.full(num_rows, np.nan)
            if "ExternalValuesMask" in current_valid.columns:
                vals = current_valid["ExternalValuesMask"].tolist()
                for i, idx in enumerate(select_indices):
                    combined.at[idx, "Power_ExternalValuesMask"] = vals[i]
            combined.loc[select_indices, "Power_FftSize"] = current_valid["FftSize"].to_numpy()
            combined.loc[select_indices, "Power_IsPowerChannelOverrange"] = current_valid[
                "IsPowerChannelOverrange"
            ].to_numpy()
            if "ValidDataMask" in current_valid.columns:
                vals = current_valid["ValidDataMask"].tolist()
                for i, idx in enumerate(select_indices):
                    combined.at[idx, "Power_ValidDataMask"] = vals[i]
            for b in range(1, 9):
                name = f"Band{b}"
                if name in current_valid.columns:
                    combined.loc[select_indices, f"Power_{name}"] = current_valid[name].to_numpy()
        elif stream_type == 4:
            combined["FFT_Channel"] = np.full(num_rows, np.nan)
            combined["FFT_FftSize"] = np.full(num_rows, np.nan)
            combined["FFT_FftOutput"] = pd.Series([np.nan] * num_rows, dtype=object)
            combined["FFT_Units"] = pd.Series([np.nan] * num_rows, dtype=object)
            combined.loc[select_indices, "FFT_Channel"] = current_valid["Channel"].to_numpy()
            combined.loc[select_indices, "FFT_FftSize"] = current_valid["FftSize"].to_numpy()
            for i, idx in enumerate(select_indices):
                combined.at[idx, "FFT_FftOutput"] = current_valid["FftOutput"].iloc[i]
                combined.at[idx, "FFT_Units"] = current_valid["Units"].iloc[i]
        elif stream_type == 5:
            obj_cols = [
                "Adaptive_CurrentAdaptiveState",
                "Adaptive_CurrentProgramAmplitudesInMilliamps",
                "Adaptive_Ld0DetectionStatus",
                "Adaptive_Ld1DetectionStatus",
                "Adaptive_PreviousAdaptiveState",
                "Adaptive_SensingStatus",
                "Adaptive_StimFlags",
                "Adaptive_Ld0_featureInputs",
                "Adaptive_Ld1_featureInputs",
            ]
            for c in obj_cols:
                combined[c] = pd.Series([np.nan] * num_rows, dtype=object)
            for c in (
                "Adaptive_IsInHoldOffOnStartup",
                "Adaptive_StateEntryCount",
                "Adaptive_StateTime",
                "Adaptive_StimRateInHz",
                "Adaptive_Ld0_fixedDecimalPoint",
                "Adaptive_Ld0_highThreshold",
                "Adaptive_Ld0_lowThreshold",
                "Adaptive_Ld0_output",
                "Adaptive_Ld1_fixedDecimalPoint",
                "Adaptive_Ld1_highThreshold",
                "Adaptive_Ld1_lowThreshold",
                "Adaptive_Ld1_output",
            ):
                combined[c] = np.full(num_rows, np.nan)

            def _put_obj(dst: str, src: str) -> None:
                vals = current_valid[src].tolist()
                for i, idx in enumerate(select_indices):
                    combined.at[idx, dst] = vals[i]

            _put_obj("Adaptive_CurrentAdaptiveState", "CurrentAdaptiveState")
            _put_obj("Adaptive_CurrentProgramAmplitudesInMilliamps", "CurrentProgramAmplitudesInMilliamps")
            combined.loc[select_indices, "Adaptive_IsInHoldOffOnStartup"] = (
                current_valid["IsInHoldOffOnStartup"].to_numpy(dtype=float)
            )
            _put_obj("Adaptive_Ld0DetectionStatus", "Ld0DetectionStatus")
            _put_obj("Adaptive_Ld1DetectionStatus", "Ld1DetectionStatus")
            _put_obj("Adaptive_PreviousAdaptiveState", "PreviousAdaptiveState")
            _put_obj("Adaptive_SensingStatus", "SensingStatus")
            combined.loc[select_indices, "Adaptive_StateEntryCount"] = current_valid[
                "StateEntryCount"
            ].to_numpy(dtype=float)
            combined.loc[select_indices, "Adaptive_StateTime"] = current_valid["StateTime"].to_numpy(
                dtype=float
            )
            _put_obj("Adaptive_StimFlags", "StimFlags")
            combined.loc[select_indices, "Adaptive_StimRateInHz"] = current_valid[
                "StimRateInHz"
            ].to_numpy(dtype=float)
            _put_obj("Adaptive_Ld0_featureInputs", "Ld0_featureInputs")
            combined.loc[select_indices, "Adaptive_Ld0_fixedDecimalPoint"] = current_valid[
                "Ld0_fixedDecimalPoint"
            ].to_numpy()
            combined.loc[select_indices, "Adaptive_Ld0_highThreshold"] = current_valid["Ld0_highThreshold"].to_numpy()
            combined.loc[select_indices, "Adaptive_Ld0_lowThreshold"] = current_valid["Ld0_lowThreshold"].to_numpy()
            combined.loc[select_indices, "Adaptive_Ld0_output"] = current_valid["Ld0_output"].to_numpy()
            _put_obj("Adaptive_Ld1_featureInputs", "Ld1_featureInputs")
            combined.loc[select_indices, "Adaptive_Ld1_fixedDecimalPoint"] = current_valid[
                "Ld1_fixedDecimalPoint"
            ].to_numpy()
            combined.loc[select_indices, "Adaptive_Ld1_highThreshold"] = current_valid["Ld1_highThreshold"].to_numpy()
            combined.loc[select_indices, "Adaptive_Ld1_lowThreshold"] = current_valid["Ld1_lowThreshold"].to_numpy()
            combined.loc[select_indices, "Adaptive_Ld1_output"] = current_valid["Ld1_output"].to_numpy()

    utc_offset = 0
    if meta_data is not None:
        utc_offset = meta_data.get("UTCoffset", 0) if isinstance(meta_data, dict) else getattr(meta_data, "UTCoffset", 0)
    local = pd.to_datetime(combined["DerivedTime"] / 1000.0, unit="s", utc=True)
    if utc_offset:
        local = local + pd.to_timedelta(float(utc_offset), unit="h")
    combined.insert(0, "localTime", local.dt.tz_localize(None))
    return combined


_DEBUG_STREAMS: dict[str, tuple[str, str]] = {
    "time_domain": ("TD", "DerivedTime"),
    "accel": ("Accel", "newDerivedTime"),
    "power": ("Power", "newDerivedTime"),
    "fft": ("FFT", "newDerivedTime"),
    "adaptive": ("Adaptive", "newDerivedTime"),
}


def create_combined_table_debug(
    timing_debug: Mapping[str, pd.DataFrame | None],
    unified_derived_times: np.ndarray,
    meta_data: Any = None,
    include: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Port of ``createCombinedTable_debugTable.m`` using ``timing_debug`` frames.

    MATLAB built this from sparse ``*_onlyTimeVariables`` plus stream-type flags.
    Python maps ``process(keep_timing_debug=True)`` packet clocks onto the
    unified grid: ``TD_systemTick``, ``TD_timestamp``, ``TD_PacketGenTime``, …
    """
    names = list(include) if include is not None else [
        n for n in _DEBUG_STREAMS if timing_debug.get(n) is not None
    ]
    first_times: list[float] = []
    last_times: list[float] = []
    for name in names:
        frame = timing_debug.get(name)
        if frame is None or len(frame) == 0:
            continue
        _, time_col = _DEBUG_STREAMS[name]
        if time_col not in frame.columns and "DerivedTime" in frame.columns:
            time_col = "DerivedTime"
        if time_col not in frame.columns:
            continue
        first_times.append(float(frame[time_col].iloc[0]))
        last_times.append(float(frame[time_col].iloc[-1]))

    unified = np.asarray(unified_derived_times, dtype=float).reshape(-1)
    if first_times:
        unified = unified[(unified >= min(first_times)) & (unified <= max(last_times))]

    debug = pd.DataFrame({"DerivedTime": unified})
    num_rows = len(debug)
    grid = debug["DerivedTime"].to_numpy()

    for name in names:
        if name not in _DEBUG_STREAMS:
            raise ValueError(
                f"combined_table_debug include must be stream names {tuple(_DEBUG_STREAMS)}, got {name!r}"
            )
        frame = timing_debug.get(name)
        if frame is None or len(frame) == 0:
            continue
        prefix, time_col = _DEBUG_STREAMS[name]
        if time_col not in frame.columns and "DerivedTime" in frame.columns:
            time_col = "DerivedTime"
        times = frame[time_col].to_numpy(dtype=float)
        select = _ismember_indices(times, grid)
        valid = select >= 0
        dest = select[valid]
        src = frame.iloc[np.flatnonzero(valid)]
        for src_col, dst_col in (
            ("systemTick", f"{prefix}_systemTick"),
            ("timestamp", f"{prefix}_timestamp"),
            ("PacketGenTime", f"{prefix}_PacketGenTime"),
        ):
            values = np.full(num_rows, np.nan)
            if src_col in src.columns:
                values[dest] = src[src_col].to_numpy(dtype=float)
            debug[dst_col] = values

    utc_offset = 0
    if meta_data is not None:
        utc_offset = (
            meta_data.get("UTCoffset", 0)
            if isinstance(meta_data, dict)
            else getattr(meta_data, "UTCoffset", 0)
        )
    local = pd.to_datetime(debug["DerivedTime"] / 1000.0, unit="s", utc=True)
    if utc_offset:
        local = local + pd.to_timedelta(float(utc_offset), unit="h")
    debug.insert(0, "localTime", local.dt.tz_localize(None))
    return debug
