"""Port of getActualAmplifierGains.m."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Union

from analysis_rcs.json_io import load_json

__all__ = ["get_actual_amplifier_gains", "amp_gains_from_records"]

_AMP_NAMES = {
    "cfg_config_data.dev.HT_sns_amp1_gain250_trim": "Amp1",
    "cfg_config_data.dev.HT_sns_amp2_gain250_trim": "Amp2",
    "cfg_config_data.dev.HT_sns_amp3_gain250_trim": "Amp3",
    "cfg_config_data.dev.HT_sns_amp4_gain250_trim": "Amp4",
}


def _scalarize(value: Any) -> Any:
    # MATLAB's JSON reader returns a 1-element array as a scalar
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def amp_gains_from_records(device_settings: list[dict]) -> dict[str, Any]:
    """Collect ``Amp1..Amp4`` actual trim values from FactorySettings records."""
    gains: dict[str, Any] = {}
    for rec in device_settings:
        factory = rec.get("FactorySettings")
        if factory is None:
            continue
        if isinstance(factory, dict):
            factory = [factory]
        for item in factory:
            if not isinstance(item, dict) or "name" not in item:
                continue
            key = _AMP_NAMES.get(item["name"])
            if key is not None:
                gains[key] = _scalarize(item["actualValue"])
    return gains


def get_actual_amplifier_gains(folder_path: Union[str, Path]) -> dict[str, Any]:
    """Return ``{'Amp1': ..., 'Amp2': ..., 'Amp3': ..., 'Amp4': ...}`` for a Device folder."""
    records = load_json(Path(folder_path) / "DeviceSettings.json")
    if isinstance(records, dict):
        records = [records]
    return amp_gains_from_records(records)
