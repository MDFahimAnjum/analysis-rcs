from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis_rcs.streams.sample_rates import get_sample_rate


def create_fft_table(jsonobj_fft: dict[str, Any]) -> pd.DataFrame:
    """Port of createFFTtable.m."""
    packets = jsonobj_fft["FftData"]
    if isinstance(packets, dict):
        packets = [packets]
    if not packets:
        return pd.DataFrame()

    headers = [p["Header"] for p in packets]
    fft_size = np.array([p["FftSize"] for p in packets], dtype=float)
    fft_size[fft_size == 0] = 64
    fft_size[fft_size == 1] = 256
    fft_size[fft_size == 3] = 1024

    table = pd.DataFrame(
        {
            "PacketGenTime": [p["PacketGenTime"] for p in packets],
            "PacketRxUnixTime": [p["PacketRxUnixTime"] for p in packets],
            "Channel": [p["Channel"] for p in packets],
            "FftOutput": [p["FftOutput"] for p in packets],
            "Units": [p.get("Units") for p in packets],
            "FftSize": fft_size,
            "TDsamplerate": get_sample_rate([p["SampleRate"] for p in packets]),
            "dataTypeSequence": [h["dataTypeSequence"] for h in headers],
            "systemTick": [h["systemTick"] for h in headers],
            "timestamp": [h["timestamp"]["seconds"] for h in headers],
        }
    )
    return table
