from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from analysis_rcs.json_io import load_json
from analysis_rcs.streams.sample_rates import get_sample_rate


def create_power_table(folder_path: Union[str, Path]) -> Optional[pd.DataFrame]:
    """Port of createPowerTable.m."""
    folder_path = Path(folder_path)
    power_path = folder_path / "RawDataPower.json"
    if not power_path.is_file():
        return None

    try:
        raw = load_json(power_path)
        if not raw or not raw.get("PowerDomainData"):
            return None

        packets = raw["PowerDomainData"]
        if isinstance(packets, dict):
            packets = [packets]

        headers = [p["Header"] for p in packets]
        power_data: dict[str, np.ndarray | list] = {
            "dataTypeSequence": np.array([h["dataTypeSequence"] for h in headers], dtype=float),
            "systemTick": np.array([h["systemTick"] for h in headers], dtype=float),
            "timestamp": np.array([h["timestamp"]["seconds"] for h in headers], dtype=float),
            "TDsamplerate": get_sample_rate([p["SampleRate"] for p in packets]),
            "PacketGenTime": np.array([p["PacketGenTime"] for p in packets], dtype=float),
            "PacketRxUnixTime": np.array([p["PacketRxUnixTime"] for p in packets], dtype=float),
            "IsPowerChannelOverrange": np.array(
                [p["IsPowerChannelOverrange"] for p in packets], dtype=float
            ),
        }

        fft_size = np.array([p["FftSize"] for p in packets], dtype=float)
        fft_size[fft_size == 0] = 64
        fft_size[fft_size == 1] = 256
        fft_size[fft_size == 3] = 1024
        power_data["FftSize"] = fft_size

        valid_mask = np.array([p["ValidDataMask"] for p in packets], dtype=int)
        external_mask = np.array([p["ExternalValuesMask"] for p in packets], dtype=int)
        power_data["ValidDataMask"] = [format(v, "08b") for v in valid_mask]
        power_data["ExternalValuesMask"] = [format(v, "08b") for v in external_mask]

        bands = np.array([p["Bands"] for p in packets], dtype=float)
        if bands.ndim == 1:
            bands = bands.reshape(-1, 1)
        for i_band in range(bands.shape[1]):
            name = f"Band{i_band + 1}"
            col = bands[:, i_band].copy()
            if np.nansum(col) == 0:
                col[:] = np.nan
            power_data[name] = col

        return pd.DataFrame(power_data)
    except Exception:
        return pd.DataFrame()
