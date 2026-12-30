from __future__ import annotations

import warnings

import numpy as np


def get_sample_rate(srates) -> np.ndarray:
    """Port of getSampleRate.m — TD sample-rate codes → Hz."""
    srates = np.asarray(srates, dtype=float).reshape(-1)
    if srates.size and np.unique(srates).size > 1:
        warnings.warn("you have non uniform sample rates in your data", stacklevel=2)
    out = srates.copy()
    out[srates == 0] = 250
    out[srates == 1] = 500
    out[srates == 2] = 1000
    return out


def get_sample_rate_acc(srates) -> np.ndarray:
    """Port of getSampleRateAcc.m — Accel sample-rate codes → Hz."""
    srates = np.asarray(srates, dtype=float).reshape(-1)
    if srates.size and np.unique(srates).size > 1:
        warnings.warn("you have non uniform sample rates in your data", stacklevel=2)
    out = srates.copy()
    out[srates == 0] = 65.104
    out[srates == 1] = 32.552
    out[srates == 2] = 16.276
    out[srates == 3] = 8.138
    out[srates == 4] = 4.069
    out[srates == 255] = np.nan
    return out
