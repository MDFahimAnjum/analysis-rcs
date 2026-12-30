from __future__ import annotations

from typing import Tuple

import numpy as np
import warnings

from analysis_rcs.timing.matlab_colon import knnsearch_1d, matlab_colon


def harmonize_time_across_data_streams(
    unified_derived_times: np.ndarray,
    derived_time_to_shift: np.ndarray,
    fs_base_time: float,
    *,
    unified_step_ms: float | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Port of harmonizeTimeAcrossDataStreams.m."""
    unified = np.asarray(unified_derived_times, dtype=float).reshape(-1)
    to_shift = np.asarray(derived_time_to_shift, dtype=float).reshape(-1)
    new_derived_time = unified.copy()
    step = float(unified_step_ms) if unified_step_ms is not None else 1000.0 / fs_base_time

    if to_shift[0] < (unified[0] - step):
        elapsed_before = unified[0] - to_shift[0]
        num_to_add = int(np.ceil(elapsed_before / step))
        time_to_append = matlab_colon(unified[0] - num_to_add * step, step, unified[0] - step)
        new_derived_time = np.concatenate([time_to_append, new_derived_time])

    if to_shift[-1] > (unified[-1] + step):
        elapsed_after = to_shift[-1] - unified[-1]
        num_to_add = int(np.ceil(elapsed_after / step))
        time_to_append = matlab_colon(unified[-1] + step, step, unified[-1] + num_to_add * step)
        new_derived_time = np.concatenate([new_derived_time, time_to_append])

    select_indices = knnsearch_1d(new_derived_time, to_shift)
    distance = np.abs(new_derived_time[select_indices] - to_shift)

    if len(np.unique(select_indices)) != len(select_indices):
        num_duplicates = len(select_indices) - len(np.unique(select_indices)) + 1
        warnings.warn(
            f"Same time assigned to {num_duplicates} set(s) of samples during time harmonization",
            stacklevel=2,
        )

    threshold = step
    if np.any(distance > threshold):
        warnings.warn(
            "Values in derivedTime_toShift are not being mapped to unifiedDerivedTimes within range",
            stacklevel=2,
        )

    to_shift_new = new_derived_time[select_indices]
    return new_derived_time, to_shift_new
