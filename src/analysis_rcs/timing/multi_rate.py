from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from analysis_rcs.timing.assign_time import assign_time
from analysis_rcs.timing.matlab_colon import knnsearch_1d


def create_data_table_with_multiple_sampling_rates(
    all_fs: Sequence[float],
    data_stream_settings: pd.DataFrame,
    outtable_data: pd.DataFrame,
    short_gaps_system_tick: bool = False,
    **assign_time_kwargs: Any,
) -> pd.DataFrame | None:
    """Port of createDataTableWithMultipleSamplingRates.m."""
    all_fs = list(all_fs)
    segment_indices: list[int] = []
    for i, fs in enumerate(all_fs):
        if i == 0 or fs != all_fs[i - 1]:
            segment_indices.append(i)

    packet_gen = outtable_data["PacketGenTime"].to_numpy(dtype=float)
    start_indices = np.full(len(segment_indices), np.nan)
    for i_seg, setting_i in enumerate(segment_indices):
        time_start = float(data_stream_settings["timeStart"].iloc[setting_i])
        time_stop = float(data_stream_settings["timeStop"].iloc[setting_i])
        temp_start = int(knnsearch_1d(packet_gen, np.array([time_start]))[0])
        temp_stop = int(knnsearch_1d(packet_gen, np.array([time_stop]))[0])
        if temp_start != temp_stop:
            start_indices[i_seg] = temp_start

    n = len(outtable_data)
    # MATLAB 1-based: stopIndices = [startIndices(2:end)-1, n]; NaN where start is NaN.
    # knn indices here are 0-based, so last packet is n-1.
    stop_indices = np.concatenate(
        [start_indices[1:] - 1, np.array([n - 1], dtype=float)]
    )
    stop_indices[np.isnan(start_indices)] = np.nan

    if np.all(np.isnan(start_indices)):
        temp = outtable_data.copy()
        temp["samplerate"] = all_fs[-1]
        temp["packetsizes"] = 1
        return assign_time(temp, short_gaps_system_tick, **assign_time_kwargs)

    pieces: list[pd.DataFrame] = []
    for i_seg in range(len(segment_indices)):
        if np.isnan(start_indices[i_seg]):
            continue
        i0 = int(start_indices[i_seg])
        i1 = int(stop_indices[i_seg])
        temp = outtable_data.iloc[i0 : i1 + 1].copy()
        # MATLAB uses all_Fs(iSegment) (segment number, not segmentIndices).
        fs = all_fs[i_seg]
        temp["samplerate"] = fs
        temp["packetsizes"] = 1
        if "StateTime" in temp.columns:
            temp["StateTime"] = temp["StateTime"] * (1.0 / fs)
        timed = assign_time(temp, short_gaps_system_tick, **assign_time_kwargs)
        if timed is not None and len(timed) > 0:
            pieces.append(timed)
    if not pieces:
        return None
    return pd.concat(pieces, ignore_index=True)
