from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Union

import numpy as np
import pandas as pd

from analysis_rcs.json_io import load_json
from analysis_rcs.settings.detector import convert_detector_codes

_ADAPTIVE_FIELDS = ("adaptiveMode", "currentState", "deltaLimitsValid", "deltasValid")
_ALL_STATES = [f"state{i}" for i in range(9)]
_MODE = {0: "Disabled", 1: "Operative", 2: "Embedded"}
_STATE = {
    0: "State 0",
    1: "State 1",
    2: "State 2",
    3: "State 3",
    4: "State 4",
    5: "State 5",
    6: "State 6",
    7: "State 7",
    8: "State 8",
    15: "No state",
}


def _convert_deltas(deltas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = copy.deepcopy(deltas)
    for i in range(min(4, len(out))):
        out[i]["fall"] = (float(out[i]["fall"]) / 655360.0) * 10.0
        out[i]["rise"] = (float(out[i]["rise"]) / 655360.0) * 10.0
    return out


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, (list, tuple, np.ndarray)) and isinstance(b, (list, tuple, np.ndarray)):
        aa = np.asarray(a, dtype=float)
        bb = np.asarray(b, dtype=float)
        if aa.shape != bb.shape:
            return False
        both_nan = np.isnan(aa) & np.isnan(bb)
        return bool(np.all(both_nan | (aa == bb)))
    if a is None or b is None:
        return a is b
    try:
        if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
            return True
    except TypeError:
        pass
    return a == b


def create_adaptive_settings_from_device_settings(
    folder_path: Union[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Port of createAdaptiveSettingsfromDeviceSettings.m."""
    records = load_json(Path(folder_path) / "DeviceSettings.json")
    if isinstance(records, dict):
        records = [records]

    detector_rows: list[dict[str, Any]] = []
    adaptive_rows: list[dict[str, Any]] = []

    updated_ld0 = None
    updated_ld1 = None
    fft_interval = None
    updated_adaptive: dict[str, Any] | None = None
    updated_deltas = None
    updated_states: dict[str, Any] | None = None
    updated_rate: Any = float("nan")

    for i_record, current in enumerate(records):
        host = current["RecordInfo"]["HostUnixTime"]
        add_entry = False
        updated_parameters: list[str] = []

        det = current.get("DetectionConfig")
        if isinstance(det, dict) and ("Ld0" in det or "Ld1" in det):
            ld0 = det.get("Ld0", updated_ld0)
            ld1 = det.get("Ld1", updated_ld1)

            if i_record == 0:
                updated_ld0 = copy.deepcopy(ld0)
                updated_ld1 = copy.deepcopy(ld1)
                add_entry = True
                updated_parameters.extend(["Ld0", "Ld1"])
            if updated_ld0 != ld0:
                updated_ld0 = copy.deepcopy(ld0)
                add_entry = True
                updated_parameters.append("Ld0")
            if updated_ld1 != ld1:
                updated_ld1 = copy.deepcopy(ld1)
                add_entry = True
                updated_parameters.append("Ld1")

        sensing = current.get("SensingConfig") or {}
        fft_cfg = sensing.get("fftConfig") or {}
        if "interval" in fft_cfg:
            fft_interval = fft_cfg["interval"]

        if add_entry:
            if fft_interval is None:
                raise ValueError("DetectionConfig present but FFT interval not yet known")
            detector_rows.append(
                {
                    "HostUnixTime": host,
                    "Ld0": convert_detector_codes(updated_ld0, fft_interval),
                    "Ld1": convert_detector_codes(updated_ld1, fft_interval),
                    "updatedParameters": list(updated_parameters),
                }
            )
            add_entry = False

        adaptive_cfg = current.get("AdaptiveConfig")
        if not isinstance(adaptive_cfg, dict):
            continue

        updated_parameters = []
        adaptive_meta = {
            field: adaptive_cfg[field] for field in _ADAPTIVE_FIELDS if field in adaptive_cfg
        }
        deltas = adaptive_cfg.get("deltas")
        if deltas is not None and not isinstance(deltas, list):
            deltas = [deltas]
        deltas = list(deltas) if deltas is not None else []

        if i_record == 0:
            updated_adaptive = copy.deepcopy(adaptive_meta)
            updated_deltas = _convert_deltas(deltas)
            add_entry = True
            updated_parameters.extend(["adaptiveMetadata", "deltas"])

        if updated_adaptive != adaptive_meta:
            updated_adaptive = copy.deepcopy(adaptive_meta)
            add_entry = True
            updated_parameters.append("adaptiveMetadata")

        # MATLAB compares converted updatedDeltas to raw deltas after first record init.
        if updated_deltas != deltas:
            updated_deltas = _convert_deltas(deltas)
            add_entry = True
            updated_parameters.append("deltas")

        temp: dict[str, Any] = {}
        rate = updated_rate
        for state_name in _ALL_STATES:
            if state_name not in adaptive_cfg:
                continue
            state = adaptive_cfg[state_name]
            temp[f"{state_name}_isValid"] = state["isValid"]
            if state["isValid"]:
                amps = []
                for i_prog in range(4):
                    amp = state[f"prog{i_prog}AmpInMilliamps"]
                    amps.append(-1.0 if amp == 25.5 else float(amp))
                temp[f"{state_name}_AmpInMilliamps"] = amps
                rate = state["rateTargetInHz"]
            else:
                temp[f"{state_name}_AmpInMilliamps"] = [-2.0, -2.0, -2.0, -2.0]

        if i_record == 0:
            for key, val in list(temp.items()):
                if isinstance(val, list) and val == [-2.0, -2.0, -2.0, -2.0]:
                    temp[key] = [float("nan")] * 4
            updated_states = copy.deepcopy(temp)
            updated_rate = rate
            add_entry = True
            updated_parameters.extend(["states", "rate"])
        elif temp and updated_states is not None:
            for key, val in temp.items():
                if not _values_equal(updated_states.get(key), val):
                    if isinstance(val, list) and val == [-2.0, -2.0, -2.0, -2.0]:
                        val = [float("nan")] * 4
                    updated_states[key] = copy.deepcopy(val)
                    updated_parameters.append(key)
                    add_entry = True

        if not _values_equal(updated_rate, rate):
            updated_rate = rate
            add_entry = True
            updated_parameters.append("rate")

        if add_entry and updated_adaptive is not None:
            mode = _MODE.get(int(updated_adaptive.get("adaptiveMode", -1)), "Unexpected")
            state_label = _STATE.get(int(updated_adaptive.get("currentState", -1)), "Unexpected")
            adaptive_rows.append(
                {
                    "HostUnixTime": host,
                    "deltas": copy.deepcopy(updated_deltas),
                    "states": copy.deepcopy(updated_states),
                    "stimRate": updated_rate,
                    "adaptiveMode": mode,
                    "currentState": state_label,
                    "deltaLimitsValid": updated_adaptive.get("deltaLimitsValid"),
                    "deltasValid": updated_adaptive.get("deltasValid"),
                    "updatedParameters": list(updated_parameters),
                }
            )

    detector_settings = pd.DataFrame(detector_rows)
    adaptive_stim_settings = pd.DataFrame(adaptive_rows)

    if len(adaptive_stim_settings) == 0:
        return detector_settings, adaptive_stim_settings, pd.DataFrame()

    embedded = np.flatnonzero(adaptive_stim_settings["adaptiveMode"].to_numpy() == "Embedded")
    all_indices = np.unique(np.concatenate([embedded, embedded + 1])) if embedded.size else np.array([], dtype=int)
    if all_indices.size and int(all_indices[-1]) >= len(adaptive_stim_settings):
        all_indices = all_indices[:-1]
    if all_indices.size:
        adaptive_embedded = (
            adaptive_stim_settings.iloc[all_indices]
            .drop(columns=["updatedParameters"], errors="ignore")
            .reset_index(drop=True)
        )
    else:
        adaptive_embedded = pd.DataFrame()

    return detector_settings, adaptive_stim_settings, adaptive_embedded
