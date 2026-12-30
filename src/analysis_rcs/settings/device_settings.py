"""Port of createDeviceSettingsTable.m (and addNewEntry_* / addRowToTable helpers).

Outputs mirror MATLAB:

* ``td_settings``    - one row per streamed TD chunk
                       (recNum, duration, timeStart, timeStop, samplingRate,
                       chan1..chan4, TDsettings)
* ``power_settings`` - one row per streamed power chunk
                       (recNum, duration, timeStart, timeStop, powerBands,
                       TDsampleRates, fftConfig)
* ``fft_settings``   - one row per streamed FFT chunk
                       (recNum, duration, timeStart, timeStop, fftConfig,
                       TDsampleRates)
* ``meta_data``      - dict (subjectID, ..., UTCoffset, battery*, ampGains)

Struct-valued MATLAB columns (``fftConfig``, ``powerBands``, ``TDsettings``)
are stored as Python dicts / lists of dicts in object columns, e.g. the power
sampling rate is ``1 / (power_settings['fftConfig'].iloc[i]['interval'] / 1000)``.
Times (``HostUnixTime``) are in ms.
"""
from __future__ import annotations

import copy
import math
import warnings
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np
import pandas as pd

from analysis_rcs.json_io import load_json
from analysis_rcs.settings.amp_gains import amp_gains_from_records
from analysis_rcs.settings.codes import (
    convert_fft_codes,
    convert_metadata_codes,
    convert_td_codes,
)
from analysis_rcs.settings.power_bands import get_power_bands

__all__ = ["create_device_settings_table", "power_sample_rates_hz"]

_NAN = float("nan")

TD_COLUMNS = [
    "recNum", "duration", "timeStart", "timeStop", "samplingRate",
    "chan1", "chan2", "chan3", "chan4", "TDsettings",
]
POWER_COLUMNS = [
    "recNum", "duration", "timeStart", "timeStop",
    "powerBands", "TDsampleRates", "fftConfig",
]
FFT_COLUMNS = [
    "recNum", "duration", "timeStart", "timeStop", "fftConfig", "TDsampleRates",
]


# --------------------------------------------------------------------------
# addNewEntry_* helpers
# --------------------------------------------------------------------------
def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


def _td_sample_rates(td_settings: Optional[list]) -> np.ndarray:
    """unique numeric TD sample rates (sorted, NaN removed)."""
    if not td_settings:
        return np.array([], dtype=float)
    rates = [
        float(td_settings[i]["sampleRate"])
        for i in range(4)
        if _is_num(td_settings[i]["sampleRate"])
    ]
    return np.unique(np.asarray(rates, dtype=float))


def _new_entry_td(action: str, rec_num: float, rec: dict, td_settings: Optional[list]):
    """Port of addNewEntry_TimeDomainSettings.m -> (newEntry, TDsettings)."""
    entry: dict[str, Any] = {
        "action": action,
        "recNum": rec_num,
        "time": rec["RecordInfo"]["HostUnixTime"],
    }
    sensing = rec.get("SensingConfig")
    if sensing is not None and "timeDomainChannels" in sensing:
        td_settings = convert_td_codes(sensing["timeDomainChannels"])
    if td_settings is None:
        raise ValueError("DeviceSettings has no SensingConfig.timeDomainChannels before first use")
    for i in range(4):
        entry[f"chan{i + 1}"] = td_settings[i]["chanFullStr"]
    entry["tdDataStruc"] = copy.deepcopy(td_settings)
    return entry, td_settings


def _new_entry_power(
    action: str,
    rec_num: float,
    rec: dict,
    td_settings: Optional[list],
    power_channels: Optional[list],
    fft_config: Optional[dict],
):
    """Port of addNewEntry_PowerDomainSettings.m -> (newEntry, powerChannels, fftConfig)."""
    entry: dict[str, Any] = {
        "action": action,
        "recNum": rec_num,
        "time": rec["RecordInfo"]["HostUnixTime"],
    }
    sensing = rec.get("SensingConfig")
    if sensing is not None and "powerChannels" in sensing:
        power_channels = sensing["powerChannels"]

    td_rates = _td_sample_rates(td_settings)
    entry["TDsampleRates"] = td_rates

    if sensing is not None and "fftConfig" in sensing:
        fft_config = convert_fft_codes(sensing["fftConfig"])
    entry["fftConfig"] = copy.deepcopy(fft_config)

    if power_channels is not None and fft_config is not None:
        entry["powerBands"] = get_power_bands(power_channels, fft_config, td_rates)
    else:
        entry["powerBands"] = None
    return entry, power_channels, fft_config


def _new_entry_fft(
    action: str,
    rec_num: float,
    rec: dict,
    td_settings: Optional[list],
    fft_config: Optional[dict],
):
    """Port of addNewEntry_FFTSettings.m -> (newEntry, fftConfig)."""
    entry: dict[str, Any] = {
        "action": action,
        "recNum": rec_num,
        "time": rec["RecordInfo"]["HostUnixTime"],
    }
    sensing = rec.get("SensingConfig")
    if sensing is not None and "fftConfig" in sensing:
        fft_config = convert_fft_codes(sensing["fftConfig"])
    entry["fftConfig"] = copy.deepcopy(fft_config)
    entry["TDsampleRates"] = _td_sample_rates(td_settings)
    return entry, fft_config


# --------------------------------------------------------------------------
# Chunk selection (shared logic of the three "clean up" loops in the .m file)
# --------------------------------------------------------------------------
def _iter_chunks(rows: list[dict], label: str):
    """Yield (recNum, selectRows, timeStart, timeStop) for each valid recording chunk."""
    rec_nums = sorted({r["recNum"] for r in rows if not _isnan(r["recNum"])})
    n_chunks = len(rec_nums)
    for i_chunk, rec_num in enumerate(rec_nums, start=1):
        select = [r for r in rows if r["recNum"] == rec_num]
        is_last = i_chunk == n_chunks
        # Not the last chunk: need exactly one start and one stop time
        if len(select) != 2 and not is_last:
            warnings.warn(f"Streaming of {label} does not have one start and one stop time")
            continue
        missing = False
        time_start = time_stop = _NAN
        if "Start" in select[0]["action"]:
            time_start = select[0]["time"]
        else:
            warnings.warn(f"Streaming of {label} does not have start time")
            missing = True

        # Last chunk may lack a stop time -> use time of the last record
        if is_last and len(select) != 2:
            time_stop = rows[-1]["time"]
        elif "Stop" in select[1]["action"]:
            time_stop = select[1]["time"]
        else:
            warnings.warn(f"Streaming of {label} does not have stop time")
            missing = True

        if not missing:
            yield rec_num, select, time_start, time_stop


def _isnan(x: Any) -> bool:
    return isinstance(x, float) and math.isnan(x)


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def create_device_settings_table(
    folder_path: Union[str, Path],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Port of createDeviceSettingsTable.m.

    Parameters
    ----------
    folder_path : Device* folder containing ``DeviceSettings.json``.

    Returns
    -------
    (td_settings, power_settings, fft_settings, meta_data)
    """
    folder_path = Path(folder_path)
    device_settings = load_json(folder_path / "DeviceSettings.json")
    if isinstance(device_settings, dict):
        device_settings = [device_settings]
    return create_device_settings_table_from_records(device_settings)


def create_device_settings_table_from_records(
    device_settings: list[dict],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Same as :func:`create_device_settings_table` for already-loaded records."""
    if isinstance(device_settings, dict):
        device_settings = [device_settings]
    first = device_settings[0]

    # ---- metaData -------------------------------------------------------
    meta_data = convert_metadata_codes(first["SubjectInfo"])
    meta_data["UTCoffset"] = first["UtcOffset"]
    batt = first["BatteryStatus"]
    meta_data["batteryLevelPercent"] = batt["batteryLevelPercent"]
    meta_data["batteryVoltage"] = batt["batteryVoltage"]
    meta_data["estimatedCapacity"] = batt["estimatedCapacity"]
    meta_data["batterySOC"] = batt["batterySOC"]
    meta_data["ampGains"] = amp_gains_from_records(device_settings)

    # ---- collect configs, config changes and stream starts/stops -------
    td_rows: list[dict] = []
    power_rows: list[dict] = []
    fft_rows: list[dict] = []

    in_td = in_power = in_fft = False
    start_td = start_power = start_fft = 1
    stop_td = stop_power = stop_fft = 1
    td_settings: Optional[list] = None
    power_channels: Optional[list] = None
    fft_config: Optional[dict] = None

    n_rec = len(device_settings)
    for rec_idx, cur in enumerate(device_settings, start=1):
        sensing = cur.get("SensingConfig")

        # -- sensing configuration updated in this record
        if sensing is not None:
            if "timeDomainChannels" in sensing:
                entry, td_settings = _new_entry_td("Sense Config", _NAN, cur, td_settings)
                td_rows.append(entry)
            if "powerChannels" in sensing:
                entry, power_channels, fft_config = _new_entry_power(
                    "Sense Config", _NAN, cur, td_settings, power_channels, fft_config
                )
                power_rows.append(entry)
            if "fftConfig" in sensing:
                entry, fft_config = _new_entry_fft(
                    "Sense Config", _NAN, cur, td_settings, fft_config
                )
                fft_rows.append(entry)

        stream = cur.get("StreamState")
        sense = cur.get("SenseState")

        # -- streaming turned on
        if stream is not None:
            if stream["TimeDomainStreamEnabled"] and not in_td:
                entry, td_settings = _new_entry_td(
                    f"Start Stream TD {start_td}", start_td, cur, td_settings
                )
                td_rows.append(entry)
                start_td += 1
                in_td = True
            if stream["PowerDomainStreamEnabled"] and not in_power:
                entry, power_channels, fft_config = _new_entry_power(
                    f"Start Stream Power {start_power}", start_power, cur,
                    td_settings, power_channels, fft_config,
                )
                power_rows.append(entry)
                start_power += 1
                in_power = True
            if stream["FftStreamEnabled"] and not in_fft:
                entry, fft_config = _new_entry_fft(
                    f"Start Stream FFT {start_fft}", start_fft, cur, td_settings, fft_config
                )
                fft_rows.append(entry)
                start_fft += 1
                in_fft = True

        # -- Option 1: streaming turned off
        if stream is not None:
            if in_td and not stream["TimeDomainStreamEnabled"]:
                entry, td_settings = _new_entry_td(
                    f"Stop Stream TD {stop_td}", stop_td, cur, td_settings
                )
                td_rows.append(entry)
                in_td = False
                stop_td += 1
            if in_power and not stream["PowerDomainStreamEnabled"]:
                entry, power_channels, fft_config = _new_entry_power(
                    f"Stop Stream Power {stop_power}", stop_power, cur,
                    td_settings, power_channels, fft_config,
                )
                power_rows.append(entry)
                in_power = False
                stop_power += 1
            if in_fft and not stream["FftStreamEnabled"]:
                entry, fft_config = _new_entry_fft(
                    f"Stop Stream FFT {stop_fft}", stop_fft, cur, td_settings, fft_config
                )
                fft_rows.append(entry)
                in_fft = False
                stop_fft += 1

        # -- Option 2: sense turned off (state == 0 means all sensing off)
        if sense is not None and "state" in sense and sense["state"] == 0:
            if in_td:
                entry, td_settings = _new_entry_td(
                    f"Stop Sense TD {stop_td}", stop_td, cur, td_settings
                )
                td_rows.append(entry)
                in_td = False
                stop_td += 1
            if in_power:
                entry, power_channels, fft_config = _new_entry_power(
                    f"Stop Sense Power {stop_power}", stop_power, cur,
                    td_settings, power_channels, fft_config,
                )
                power_rows.append(entry)
                in_power = False
                stop_power += 1
            if in_fft:
                entry, fft_config = _new_entry_fft(
                    f"Stop Sense FFT {stop_fft}", stop_fft, cur, td_settings, fft_config
                )
                fft_rows.append(entry)
                in_fft = False
                stop_fft += 1

        # -- Option 3: last record (stop time if none was recorded)
        if rec_idx == n_rec:
            entry, td_settings = _new_entry_td("Last record", _NAN, cur, td_settings)
            td_rows.append(entry)
            entry, power_channels, fft_config = _new_entry_power(
                "Last record", _NAN, cur, td_settings, power_channels, fft_config
            )
            power_rows.append(entry)
            entry, fft_config = _new_entry_fft(
                "Last record", _NAN, cur, td_settings, fft_config
            )
            fft_rows.append(entry)

    # ---- TIME DOMAIN output --------------------------------------------
    td_out: list[dict] = []
    for rec_num, select, t_start, t_stop in _iter_chunks(td_rows, "time domain data"):
        first_row = select[0]
        row: dict[str, Any] = {
            "recNum": rec_num,
            "duration": t_stop - t_start,
            "timeStart": t_start,
            "timeStop": t_stop,
            "samplingRate": _NAN,
        }
        for i in range(4):
            chan = f"chan{i + 1}"
            sr = first_row["tdDataStruc"][i]["sampleRate"]
            if sr not in ("Disabled", "Unexpected"):
                row["samplingRate"] = sr
                row[chan] = first_row[chan]
            else:
                row[chan] = _NAN
        if _isnan(row["samplingRate"]):
            # all channels disabled: infer from channel strings (as in the .m file)
            joined = " ".join(str(row[f"chan{i}"]) for i in range(1, 5))
            for tag, val in (("SR-250", 250), ("SR-500", 500), ("SR-1000", 1000)):
                if tag in joined:
                    row["samplingRate"] = val
                    break
        row["TDsettings"] = first_row["tdDataStruc"]
        td_out.append(row)

    # ---- POWER DOMAIN output -------------------------------------------
    power_out: list[dict] = []
    for rec_num, select, t_start, t_stop in _iter_chunks(power_rows, "power data"):
        power_out.append(
            {
                "recNum": rec_num,
                "duration": t_stop - t_start,
                "timeStart": t_start,
                "timeStop": t_stop,
                "powerBands": select[0]["powerBands"],
                "TDsampleRates": select[0]["TDsampleRates"],
                "fftConfig": select[0]["fftConfig"],
            }
        )

    # ---- FFT output ----------------------------------------------------
    fft_out: list[dict] = []
    has_chunks = any(not _isnan(r["recNum"]) for r in fft_rows)
    if not has_chunks:
        # FFT never streamed; still keep fftConfig (e.g. for adaptive) from first row
        sel = fft_rows[0]
        fft_out.append(
            {
                "recNum": _NAN,
                "duration": _NAN,
                "timeStart": _NAN,
                "timeStop": _NAN,
                "fftConfig": sel["fftConfig"],
                "TDsampleRates": sel["TDsampleRates"],
            }
        )
    else:
        for rec_num, select, t_start, t_stop in _iter_chunks(fft_rows, "FFT data"):
            fft_out.append(
                {
                    "recNum": rec_num,
                    "duration": t_stop - t_start,
                    "timeStart": t_start,
                    "timeStop": t_stop,
                    "fftConfig": select[0]["fftConfig"],
                    "TDsampleRates": select[0]["TDsampleRates"],
                }
            )

    return (
        _frame(td_out, TD_COLUMNS),
        _frame(power_out, POWER_COLUMNS),
        _frame(fft_out, FFT_COLUMNS),
        meta_data,
    )


def _frame(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(index=range(len(rows)), columns=columns, dtype=object)
    for c in columns:
        df[c] = pd.Series([r[c] for r in rows], index=df.index, dtype=object)
    for c in ("recNum", "duration", "timeStart", "timeStop"):
        df[c] = df[c].astype(float)
    return df


def power_sample_rates_hz(power_settings: pd.DataFrame) -> list[float]:
    """``1 / (fftConfig.interval / 1000)`` per settings row (ProcessRCS all_powerFs)."""
    rates: list[float] = []
    for _, row in power_settings.iterrows():
        cfg = row.get("fftConfig")
        if cfg is None:
            continue
        interval = cfg["interval"] if isinstance(cfg, dict) else cfg.interval
        rates.append(1.0 / (float(interval) / 1000.0))
    return rates
