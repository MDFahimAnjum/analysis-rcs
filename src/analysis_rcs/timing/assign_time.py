from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd

from analysis_rcs.timing.delta_tick import calculate_delta_system_tick
from analysis_rcs.timing.matlab_colon import matlab_colon


def assign_time(
    input_data_table: pd.DataFrame,
    short_gaps_system_tick: bool = False,
    *,
    time_difference_tol_s: float = 100.0,
    short_gap_s: float = 6.0,
    backward_packet_gen_ms: float = 500.0,
    system_tick_min_cutoff: float = 1000.0,
) -> Optional[pd.DataFrame]:
    """Port of assignTime.m — derive per-sample DerivedTime.

    Keyword defaults match the MATLAB source (``timeDifferenceTol = 100`` s,
    short-gap threshold 6 s, backward PacketGenTime 500 ms, systemTick cutoff
    ``max(0.5*expectedElapsed, 1000)``).
    """
    indices_of_timestamps = np.flatnonzero(~np.isnan(input_data_table["timestamp"].to_numpy()))
    data_table_original = input_data_table.iloc[indices_of_timestamps].copy().reset_index(drop=True)

    # --- Identify packets for rejection ---
    median_timestamp = np.median(data_table_original["timestamp"].to_numpy())
    num_secs = 24 * 60 * 60
    bad_date = np.flatnonzero(
        (data_table_original["timestamp"].to_numpy() > median_timestamp + num_secs)
        | (data_table_original["timestamp"].to_numpy() < median_timestamp - num_secs)
    )

    packet_indices_neg_gen = np.flatnonzero(data_table_original["PacketGenTime"].to_numpy() <= 0)

    temp_start_candidates = np.setdiff1d(
        np.arange(len(indices_of_timestamps)), packet_indices_neg_gen, assume_unique=False
    )
    if temp_start_candidates.size == 0:
        return None
    temp_start_index = int(temp_start_candidates.min())

    elapsed_timestamp = (
        data_table_original["timestamp"].to_numpy()[temp_start_index:]
        - data_table_original["timestamp"].to_numpy()[temp_start_index]
    )
    elapsed_packet_gen = (
        data_table_original["PacketGenTime"].to_numpy()[temp_start_index:]
        - data_table_original["PacketGenTime"].to_numpy()[temp_start_index]
    ) / 1000.0
    time_difference = np.abs(elapsed_timestamp - elapsed_packet_gen)
    warnings.warn(f"timeDifferenceTol is {time_difference_tol_s} seconds", stacklevel=2)
    # MATLAB: packetIndices_outlierPacketGenTime = find(timeDifference > tol)
    # with timeDifference computed on (temp_startIndex:end), but find indices are
    # used directly as packet indices into dataTable_original (no + temp_startIndex-1).
    # Match that behavior for numerical parity when early packets were excluded.
    packet_indices_outlier = np.flatnonzero(time_difference > time_difference_tol_s)

    dts = data_table_original["dataTypeSequence"].to_numpy()
    sticks = data_table_original["systemTick"].to_numpy()
    duplicate_first_index = np.intersect1d(
        np.flatnonzero(np.diff(dts) == 0),
        np.flatnonzero(np.diff(sticks) == 0),
    )

    packet_gen = data_table_original["PacketGenTime"].to_numpy()
    packet_gen_diffs = np.diff(packet_gen)
    diff_indices = np.flatnonzero(packet_gen_diffs < -float(backward_packet_gen_ms))

    num_packets_orig = len(data_table_original)
    indices_back_in_time: list[int] = []
    for diff_idx in diff_indices:
        if (diff_idx + 1) < num_packets_orig:
            indices_back_in_time.append(diff_idx + 1)
        if (diff_idx + 2) < num_packets_orig:
            indices_back_in_time.append(diff_idx + 2)
        counter = 3
        while (
            counter <= 6
            and (diff_idx + counter) < num_packets_orig
            and packet_gen[diff_idx + counter] < packet_gen[diff_idx]
        ):
            indices_back_in_time.append(diff_idx + counter)
            counter += 1

    packets_to_remove = np.unique(
        np.concatenate(
            [
                bad_date,
                packet_indices_neg_gen,
                duplicate_first_index + 1,
                np.asarray(indices_back_in_time, dtype=int),
                packet_indices_outlier,
            ]
        )
    ).astype(int)

    packets_to_keep = np.setdiff1d(np.arange(num_packets_orig), packets_to_remove)
    data_table = data_table_original.iloc[packets_to_keep].copy().reset_index(drop=True)
    del data_table_original

    # --- Identify gaps / chunk ends ---
    samplerates = data_table["samplerate"].to_numpy()
    if np.unique(samplerates).size != 1:
        indices_change_fs = np.flatnonzero(np.diff(samplerates) != 0)
    else:
        indices_change_fs = np.array([], dtype=int)
    max_fs = float(np.max(np.unique(samplerates)))

    ts = data_table["timestamp"].to_numpy()
    dts = data_table["dataTypeSequence"].to_numpy()
    indices_timestamp_flagged = np.intersect1d(
        np.flatnonzero(np.diff(ts) != 0),
        np.flatnonzero(np.diff(ts) != 1),
    )
    indices_dtype_flagged = np.intersect1d(
        np.flatnonzero(np.diff(dts) != 1),
        np.flatnonzero(np.diff(dts) != -255),
    )

    num_packets = len(data_table)
    system_tick = data_table["systemTick"].to_numpy()
    diff_system_tick = np.full(num_packets, np.nan)
    for i_packet in range(1, num_packets):
        diff_system_tick[i_packet] = (system_tick[i_packet] + (2**16) - system_tick[i_packet - 1]) % (
            2**16
        )

    packetsizes = data_table["packetsizes"].to_numpy()
    expected_elapsed = packetsizes * (1.0 / samplerates) * 1e4
    cutoff_values = np.maximum(
        0.5 * expected_elapsed, np.full(num_packets, float(system_tick_min_cutoff))
    )
    # MATLAB: find(abs(expectedElapsed(2:end)-diff_systemTick(2:end)) > cutoff(2:end))
    # returns 1-based indices into the (2:end) slice, then uses those values directly as
    # packet indices for chunk ends. find==1 → chunk end at packet 1 (1-based).
    # flatnonzero==0 must therefore be used as packet index 0 (no +1).
    indices_system_tick_flagged = np.flatnonzero(
        np.abs(expected_elapsed[1:] - diff_system_tick[1:]) > cutoff_values[1:]
    )

    all_flagged = np.unique(
        np.concatenate(
            [
                indices_change_fs,
                indices_timestamp_flagged,
                indices_dtype_flagged,
                indices_system_tick_flagged,
            ]
        )
    ).astype(int)

    chunk_indices = _build_chunk_indices_matlab(all_flagged, num_packets)

    num_chunks = len(chunk_indices)
    chunks_with_timing_from_previous: list[int] = []
    elapsed_system_tick_gaps = np.full(max(num_chunks - 1, 0), np.nan)

    if short_gaps_system_tick and num_chunks > 1:
        indices_first = np.array([c[0] for c in chunk_indices])
        indices_last = np.array([c[-1] for c in chunk_indices])
        timestamps_first = ts[indices_first]
        timestamps_last = ts[indices_last]
        timestamp_gaps = timestamps_first[1:] - timestamps_last[:-1]
        for i_gap, gap in enumerate(timestamp_gaps):
            if gap < short_gap_s and indices_last[i_gap] not in indices_change_fs:
                chunks_with_timing_from_previous.append(i_gap + 1)
                elapsed_system_tick_gaps[i_gap] = calculate_delta_system_tick(
                    system_tick[indices_last[i_gap]],
                    system_tick[indices_first[i_gap + 1]],
                )

    # --- Median error per chunk ---
    diff_packet_gen_time = np.empty(num_packets)
    diff_packet_gen_time[0] = 1.0
    diff_packet_gen_time[1:] = np.diff(data_table["PacketGenTime"].to_numpy()) * 1e1

    single_packet_chunks: list[int] = []
    median_error = np.full(num_chunks, np.nan)
    for i_chunk, current_indices in enumerate(chunk_indices):
        if len(current_indices) == 1:
            single_packet_chunks.append(i_chunk)
            median_error[i_chunk] = 0.0
        else:
            idx = current_indices[1:]
            error = expected_elapsed[idx] - diff_packet_gen_time[idx]
            median_error[i_chunk] = float(np.median(error))

    # --- Corrected align times ---
    corrected_align_time = np.full(num_chunks, np.nan)
    for i_chunk in range(num_chunks):
        if short_gaps_system_tick and i_chunk in chunks_with_timing_from_previous:
            fs_prev = float(data_table["samplerate"].iloc[chunk_indices[i_chunk - 1][0]])
            all_psz_prev = data_table["packetsizes"].to_numpy()[chunk_indices[i_chunk - 1]]
            other_time_prev = np.sum(all_psz_prev[1:]) * (1.0 / fs_prev) * 1000.0
            corrected_align_time[i_chunk] = (
                corrected_align_time[i_chunk - 1]
                + elapsed_system_tick_gaps[i_chunk - 1] * 1e-1
                + other_time_prev
            )
        else:
            align_time = float(data_table["PacketGenTime"].iloc[chunk_indices[i_chunk][0]])
            corrected_align_time[i_chunk] = align_time + median_error[i_chunk] * 1e-1

    if np.all(np.isnan(corrected_align_time)):
        return None

    delta_time = 1.0 / max_fs * 1000.0
    multiples = np.floor(((corrected_align_time - corrected_align_time[0]) / delta_time) + 0.5)
    corrected_align_time_shifted = corrected_align_time[0] + (multiples * delta_time)

    # --- Remove bad packets from full sample table ---
    output = input_data_table.copy()
    samples_to_remove: list[int] = []
    packets_to_remove_list = packets_to_remove.tolist()
    if 0 in packets_to_remove_list:
        samples_to_remove.extend(range(0, int(indices_of_timestamps[0]) + 1))
        packets_to_remove_list = [p for p in packets_to_remove_list if p != 0]

    for packet_idx in packets_to_remove_list:
        # MATLAB: toRemove_start = indicesOfTimestamps(packetsToRemove - 1) + 1
        # packetsToRemove is 1-based packet index into original packet list
        # 0-based packet_idx corresponds to MATLAB packet_idx+1
        start = int(indices_of_timestamps[packet_idx - 1]) + 1
        stop = int(indices_of_timestamps[packet_idx])
        samples_to_remove.extend(range(start, stop + 1))

    if samples_to_remove:
        output = output.drop(index=sorted(set(samples_to_remove))).reset_index(drop=True)

    indices_of_timestamps_cleaned = np.flatnonzero(~np.isnan(output["timestamp"].to_numpy()))

    chunk_packet_start = np.zeros(num_chunks, dtype=int)
    chunk_sample_start = np.zeros(num_chunks, dtype=int)
    chunk_sample_end = np.zeros(num_chunks, dtype=int)
    for i_chunk, current_packets in enumerate(chunk_indices):
        chunk_packet_start[i_chunk] = int(indices_of_timestamps_cleaned[current_packets[0]])
        if current_packets[0] == 0:
            chunk_sample_start[i_chunk] = 0
        else:
            chunk_sample_start[i_chunk] = int(indices_of_timestamps_cleaned[current_packets[0] - 1]) + 1
        chunk_sample_end[i_chunk] = int(indices_of_timestamps_cleaned[current_packets[-1]])

    derived_time = np.full(len(output), np.nan)
    for i_chunk in range(num_chunks):
        current_fs = float(output["samplerate"].iloc[chunk_packet_start[i_chunk]])
        elapsed_before = (chunk_packet_start[i_chunk] - chunk_sample_start[i_chunk]) * (
            1000.0 / current_fs
        )
        elapsed_after = (chunk_sample_end[i_chunk] - chunk_packet_start[i_chunk]) * (
            1000.0 / current_fs
        )
        start_t = corrected_align_time_shifted[i_chunk] - elapsed_before
        stop_t = corrected_align_time_shifted[i_chunk] + elapsed_after
        n_samples = chunk_sample_end[i_chunk] - chunk_sample_start[i_chunk] + 1
        times = matlab_colon(start_t, 1000.0 / current_fs, stop_t)
        if times.size != n_samples:
            raise ValueError(
                f"DerivedTime colon produced {times.size} samples for a chunk of {n_samples}"
            )
        derived_time[chunk_sample_start[i_chunk] : chunk_sample_end[i_chunk] + 1] = times

    # Remove backwards / duplicate DerivedTime
    indices_to_remove: list[int] = []
    current_value = derived_time[0]
    next_value = derived_time[1] if len(derived_time) > 1 else np.nan
    for i_sample in range(len(derived_time) - 1):
        if current_value < next_value:
            current_value = derived_time[i_sample + 1]
        else:
            indices_to_remove.append(i_sample + 1)
        if i_sample < len(derived_time) - 2:
            next_value = derived_time[i_sample + 2]

    unique_vals, unique_indices = np.unique(derived_time, return_index=True)
    if len(derived_time) != len(unique_vals):
        duplicate_indices = np.setdiff1d(np.arange(len(derived_time)), unique_indices)
    else:
        duplicate_indices = np.array([], dtype=int)

    combined_to_remove = np.union1d(np.asarray(indices_to_remove, dtype=int), duplicate_indices)
    output = output.copy()
    output["DerivedTime"] = derived_time
    rows_to_remove = np.union1d(np.flatnonzero(np.isnan(derived_time)), combined_to_remove)
    if rows_to_remove.size:
        output = output.drop(index=rows_to_remove).reset_index(drop=True)

    # Move timing columns first (MATLAB movevars)
    front = [
        "DerivedTime",
        "timestamp",
        "systemTick",
        "PacketGenTime",
        "PacketRxUnixTime",
        "dataTypeSequence",
        "samplerate",
        "packetsizes",
    ]
    rest = [c for c in output.columns if c not in front]
    output = output[front + rest]
    return output


def _build_chunk_indices_matlab(all_flagged: np.ndarray, num_packets: int) -> list[np.ndarray]:
    """Faithful port of MATLAB chunkIndices construction in assignTime.m."""
    if all_flagged.size == 0:
        return [np.arange(num_packets)]

    chunk_indices: list[np.ndarray] = []
    current_start_index = 0  # index into all_flagged
    for i_chunk in range(len(all_flagged)):
        if i_chunk == 0:
            chunk_indices.append(np.arange(0, all_flagged[0] + 1))
            current_start_index = 0
            if len(all_flagged) == 1:
                chunk_indices.append(np.arange(all_flagged[0] + 1, num_packets))
        elif i_chunk == len(all_flagged) - 1:
            chunk_indices.append(
                np.arange(all_flagged[current_start_index] + 1, all_flagged[current_start_index + 1] + 1)
            )
            chunk_indices.append(np.arange(all_flagged[current_start_index + 1] + 1, num_packets))
        else:
            chunk_indices.append(
                np.arange(all_flagged[current_start_index] + 1, all_flagged[current_start_index + 1] + 1)
            )
            current_start_index += 1
    # Filter empty chunks
    return [c for c in chunk_indices if c.size > 0]
