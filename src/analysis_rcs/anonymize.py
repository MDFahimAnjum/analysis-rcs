"""Scrub identifiers from raw Device JSON.

Port of the file set and output folder of ``rcs_anonymize.m``. MATLAB edits
slices of the raw text, which removes commas and writes numbers with leading
zeros, so ``DeviceSettings.json`` is no longer valid JSON. This module replaces
the same fields and writes valid JSON.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Union

_DEVICE_SETTINGS = "DeviceSettings.json"
_OTHER_FILES = (
    "AdaptiveLog",
    "DiagnosticsLog",
    "ErrorLog",
    "EventLog",
    "RawDataAccel",
    "RawDataFFT",
    "RawDataPower",
    "RawDataTD",
    "StimLog",
    "TimeSync",
)

_STRING_KEYS = (
    "DeviceId",
    "PtmSerialNumber",
    "RtmSerialNumber",
    "SerialNumber",
    "ID",
)
_SERIAL_ARRAY_KEYS = ("deviceSerialNumber", "hybridSerialNumber", "telMDeviceId")
_ZERO_NUMBER_KEYS = ("BirthDateUnixTime",)


def rcs_anonymize(
    device_folder: Union[str, Path],
    *,
    replace: bool = False,
) -> Path:
    """Scrub identifiers from RC+S raw JSON.

    ``replace=False`` (default) writes ``<parent>/DeviceNPC_Anonymized/``
    (MATLAB hard-codes that folder name). ``replace=True`` overwrites in place.

    ``DeviceSettings.json`` is parsed and rewritten. String identifiers become
    the same number of ``0`` characters. Serial-number arrays keep their commas,
    and each element becomes ``0``. ``implantDate.seconds`` and
    ``BirthDateUnixTime`` become ``0``. Other JSON files have ``DeviceId``
    replaced. Empty ``[]`` log files are skipped.

    Recording timestamps and other fields, including lead location in the event
    log, are left unchanged.
    """
    src = Path(device_folder)
    settings_path = src / _DEVICE_SETTINGS
    if not settings_path.is_file():
        raise FileNotFoundError(f"No DeviceSettings.json in {src}")

    text = settings_path.read_text(encoding="utf-8-sig")
    text = _anonymize_device_settings(text)

    if replace:
        out_dir = src
    else:
        out_dir = src.parent / "DeviceNPC_Anonymized"
        out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / _DEVICE_SETTINGS).write_text(text, encoding="utf-8")

    for stem in _OTHER_FILES:
        fn = src / f"{stem}.json"
        if not fn.is_file():
            continue
        out_text = fn.read_text(encoding="utf-8")
        if out_text == "[]":
            continue
        out_text = _replace_key_value(out_text, "DeviceId", _find_device_id_string)
        (out_dir / f"{stem}.json").write_text(out_text, encoding="utf-8")
    return out_dir


def _anonymize_device_settings(text: str) -> str:
    data = json.loads(text)
    _scrub(data)
    return json.dumps(data, separators=(",", ":"))


def _scrub(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _STRING_KEYS and isinstance(item, str):
                value[key] = "0" * len(item)
            elif key in _SERIAL_ARRAY_KEYS and isinstance(item, list):
                value[key] = [0] * len(item)
            elif key in _ZERO_NUMBER_KEYS and isinstance(item, (int, float)):
                value[key] = 0
            elif key == "implantDate" and isinstance(item, dict) and "seconds" in item:
                item["seconds"] = 0
                _scrub(item)
            else:
                _scrub(item)
    elif isinstance(value, list):
        for item in value:
            _scrub(item)


def _replace_key_value(text: str, key: str, finder) -> str:
    offending = finder(text, key)
    if not offending:
        return text
    return text.replace(offending, "0" * len(offending))


def _find_device_id_string(text: str, key: str) -> str | None:
    # MATLAB: first 50 chars from first regexp hit; value between 2nd and 3rd "
    idx = text.find(key)
    if idx < 0:
        return None
    raw = text[idx : idx + 51]
    quotes = [m.start() for m in re.finditer(r'"', raw)]
    if len(quotes) < 3:
        return None
    return raw[quotes[1] + 1 : quotes[2]]
