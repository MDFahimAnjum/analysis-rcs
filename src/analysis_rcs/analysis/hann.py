"""Port of hannWindow.m (device-style Hann with 25/50/100% load)."""
from __future__ import annotations

import numpy as np

_ALIASES = {
    "100%": "100% Hann",
    "100% Hann": "100% Hann",
    "50%": "50% Hann",
    "50% Hann": "50% Hann",
    "25%": "25% Hann",
    "25% Hann": "25% Hann",
}


def hann_window(length: int, percentage: str = "100% Hann") -> np.ndarray:
    """Port of ``hannWindow(L, percentage)``.

    ``percentage`` is ``'100% Hann'``, ``'50% Hann'``, or ``'25% Hann'``
    (MATLAB ``fftConfig.windowLoad`` after ``convertFFTCodes``).
    """
    L = int(length)
    if L <= 1:
        raise ValueError("window length L must be > 1")
    key = _ALIASES.get(str(percentage), str(percentage))
    n = np.arange(L, dtype=float)
    if key == "100% Hann":
        hann_win = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (L - 1)))
    elif key == "50% Hann":
        temp = 0.5 * (1.0 - np.cos(4.0 * np.pi * n / (L - 1)))
        hann_win = _set_hann_window(temp)
    elif key == "25% Hann":
        temp = 0.5 * (1.0 - np.cos(8.0 * np.pi * n / (L - 1)))
        hann_win = _set_hann_window(temp)
    else:
        raise ValueError(f"unsupported Hann percentage: {percentage!r}")

    # MATLAB: if length(hann_win) > L && mod(length(hann_win), L) == 2
    # sethannwindow concatenates to L+2; drop first and last to recover L.
    if hann_win.size > L and hann_win.size % L == 2:
        hann_win = hann_win[1:-1]
    return np.asarray(hann_win, dtype=float)


def _find_peaks_matlab(x: np.ndarray) -> np.ndarray:
    """MATLAB ``findpeaks`` default: strictly greater than both neighbors."""
    x = np.asarray(x, dtype=float).reshape(-1)
    if x.size < 3:
        return np.array([], dtype=int)
    return np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])) + 1


def _set_hann_window(temp_win: np.ndarray) -> np.ndarray:
    """Port of ``sethannwindow``: flatten between first and last peaks.

    MATLAB builds ``[left, ones(last-first+1), right]`` (length ``L+2``);
    ``hannWindow`` then trims the extra two samples.
    """
    peaks = _find_peaks_matlab(temp_win)
    if peaks.size == 0:
        return np.asarray(temp_win, dtype=float)
    i0 = int(peaks[0])
    i1 = int(peaks[-1])
    left = temp_win[: i0 + 1]
    middle = np.ones(i1 - i0 + 1, dtype=float)
    right = temp_win[i1:]
    return np.concatenate([left, middle, right])
