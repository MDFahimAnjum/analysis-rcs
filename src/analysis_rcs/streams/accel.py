from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import pandas as pd

from analysis_rcs.streams.sample_rates import get_sample_rate_acc


def create_accel_table(jsonobj_accel: dict[str, Any]) -> Tuple[pd.DataFrame, np.ndarray]:
    """Port of createAccelTable.m."""
    packets = jsonobj_accel["AccelData"]
    if isinstance(packets, dict):
        packets = [packets]

    sample_rate_codes = np.array([p["SampleRate"] for p in packets], dtype=float)
    srates = get_sample_rate_acc(sample_rate_codes)

    data_sizes = np.array([p["Header"]["dataSize"] for p in packets], dtype=float)
    packet_sizes = data_sizes / 8.0
    nrows = int(packet_sizes.sum())

    all_var_names = [
        "XSamples",
        "YSamples",
        "ZSamples",
        "systemTick",
        "timestamp",
        "samplerate",
        "PacketGenTime",
        "PacketRxUnixTime",
        "packetsizes",
        "dataTypeSequence",
    ]
    outdat = np.full((nrows, len(all_var_names)), np.nan, dtype=float)

    current_index = 0
    for p_idx, packet in enumerate(packets):
        psz = int(packet_sizes[p_idx])
        row_start = current_index
        row_end = current_index + psz
        current_index = row_end
        packet_idx = current_index - 1

        outdat[row_start:row_end, 0] = np.asarray(packet["XSamples"], dtype=float)
        outdat[row_start:row_end, 1] = np.asarray(packet["YSamples"], dtype=float)
        outdat[row_start:row_end, 2] = np.asarray(packet["ZSamples"], dtype=float)

        header = packet["Header"]
        outdat[packet_idx, 3] = header["systemTick"]
        outdat[packet_idx, 4] = header["timestamp"]["seconds"]
        outdat[packet_idx, 5] = srates[p_idx]
        outdat[packet_idx, 6] = packet["PacketGenTime"]
        outdat[packet_idx, 7] = packet["PacketRxUnixTime"]
        outdat[packet_idx, 8] = psz
        outdat[packet_idx, 9] = header["dataTypeSequence"]

    outtable = pd.DataFrame(outdat, columns=all_var_names)
    return outtable, srates
