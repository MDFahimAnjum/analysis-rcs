from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import pandas as pd

from analysis_rcs.streams.sample_rates import get_sample_rate


def create_time_domain_table(td_dat: dict[str, Any]) -> Tuple[pd.DataFrame, np.ndarray]:
    """Port of createTimeDomainTable.m."""
    packets = td_dat["TimeDomainData"]
    if isinstance(packets, dict):
        packets = [packets]

    sample_rate_codes = np.array([p["SampleRate"] for p in packets], dtype=float)
    srates = get_sample_rate(sample_rate_codes)

    n_chans = np.array([len(p["ChannelSamples"]) for p in packets], dtype=float)
    data_sizes = np.array([p["Header"]["dataSize"] for p in packets], dtype=float)
    packet_sizes = (data_sizes / n_chans) / 2.0  # bits → samples per channel

    nrows = int(packet_sizes.sum())
    all_var_names = [
        "key0",
        "key1",
        "key2",
        "key3",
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
        packet_idx = current_index - 1  # last sample in packet

        for sample in packet["ChannelSamples"]:
            col = int(sample["Key"])  # zero-indexed channel → key0..
            outdat[row_start:row_end, col] = np.asarray(sample["Value"], dtype=float)

        header = packet["Header"]
        outdat[packet_idx, 4] = header["systemTick"]
        outdat[packet_idx, 5] = header["timestamp"]["seconds"]
        outdat[packet_idx, 6] = srates[p_idx]
        outdat[packet_idx, 7] = packet["PacketGenTime"]
        outdat[packet_idx, 8] = packet["PacketRxUnixTime"]
        outdat[packet_idx, 9] = psz
        outdat[packet_idx, 10] = header["dataTypeSequence"]

    outtable = pd.DataFrame(outdat, columns=all_var_names)
    return outtable, srates
