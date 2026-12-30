"""Manufacturer TD mV → RC+S internal units (transformTDtoRCS.m) and FFT hop."""
from __future__ import annotations

import numpy as np

# Constant from Medtronic / MATLAB transformTDtoRCS
FP_READ_UNITS_VALUE = 48644.8683623726


def transform_td_to_rcs(keych: np.ndarray, amp_gain: float) -> np.ndarray:
    """Port of ``transformTDtoRCS(keych, AmpGain)``.

    Mean is removed on finite samples only; NaNs stay NaN.
    ``amp_gain`` is the per-channel trim from ``meta_data['ampGains']['AmpN']``.
    """
    x = np.asarray(keych, dtype=float).reshape(-1)
    out = np.full(x.shape, np.nan, dtype=float)
    finite = np.isfinite(x)
    if not np.any(finite):
        return out
    centered = x[finite] - np.mean(x[finite])
    lfp_gain = 250.0 * (float(amp_gain) / 255.0)
    out[finite] = centered * (lfp_gain * FP_READ_UNITS_VALUE) / (1000.0 * 1.2)
    return out


def fft_size_actual(fft_size: int) -> int:
    """Device hop uses 62 / 250 / 1000 samples for coded sizes 64 / 256 / 1024."""
    mapping = {64: 62, 256: 250, 1024: 1000}
    if int(fft_size) not in mapping:
        raise ValueError(f"unexpected FFT size {fft_size}")
    return mapping[int(fft_size)]


def fft_overlap(fft_size: int, sample_rate_hz: float, interval_ms: float) -> float:
    """MATLAB ``1 - (sr * interval / 1e3 / fftSizeActual)``."""
    actual = fft_size_actual(int(fft_size))
    return 1.0 - (float(sample_rate_hz) * float(interval_ms) / 1e3 / actual)


def window_hop(fft_size: int, sample_rate_hz: float, interval_ms: float) -> int:
    """MATLAB ``stime = stime + (L - ceil(L * overlap))`` with L = fftSize."""
    L = int(fft_size)
    overlap = fft_overlap(L, sample_rate_hz, interval_ms)
    hop = int(L - np.ceil(L * overlap))
    if hop <= 0:
        raise ValueError(f"non-positive FFT hop {hop} (L={L}, overlap={overlap})")
    return hop


def window_starts(
    n_samples: int,
    fft_size: int,
    sample_rate_hz: float,
    interval_ms: float,
) -> np.ndarray:
    """0-based window starts matching ``getPowerFromTimeDomain`` / ``calculateNewPower``.

    MATLAB uses 1-based ``stime``, requires ``stime + L <= n`` (so the last
    sample of the window is at most ``n-1`` in 1-based, i.e. the window never
    includes the final sample), iterates
    ``ceil(n / L / (1-overlap))`` times, and hops by ``L - ceil(L*overlap)``.
    """
    L = int(fft_size)
    n = int(n_samples)
    overlap = fft_overlap(L, sample_rate_hz, interval_ms)
    hop = window_hop(L, sample_rate_hz, interval_ms)
    denom = 1.0 - overlap
    if denom <= 0 or n <= L or L <= 0:
        return np.array([], dtype=int)
    total = int(np.ceil(n / L / denom))
    # 0-based starts with stime+L <= n  <=>  start <= n-L-1
    starts = np.arange(0, n - L, hop, dtype=int)
    return starts[:total]


def rcs_band_power(window: np.ndarray, hann_win: np.ndarray, fft_size: int) -> np.ndarray:
    """Single-sided scaled power spectrum used by getPowerFromTimeDomain / calculateNewPower.

    Returns length ``L/2`` (MATLAB ``fftPower``), 0-based. MATLAB indexes bins
    with 1-based ``binStart:binEnd``.
    """
    L = int(fft_size)
    x = np.asarray(window, dtype=float).reshape(-1) * np.asarray(hann_win, dtype=float).reshape(-1)
    spectrum = np.fft.fft(x, n=L)
    ssb = spectrum[: L // 2].copy()
    ssb[1:] = 2.0 * ssb[1:]
    yfft = np.abs(ssb / (L / 2.0))
    return 2.0 * (yfft**2)


def rcs_band_power_windows(
    windows: np.ndarray,
    hann_win: np.ndarray,
    fft_size: int,
) -> np.ndarray:
    """Vectorized ``rcs_band_power`` for shape ``(n_windows, L)``."""
    L = int(fft_size)
    w = np.asarray(windows, dtype=float) * np.asarray(hann_win, dtype=float).reshape(1, -1)
    spectrum = np.fft.fft(w, n=L, axis=1)
    ssb = spectrum[:, : L // 2].copy()
    ssb[:, 1:] = 2.0 * ssb[:, 1:]
    yfft = np.abs(ssb / (L / 2.0))
    return 2.0 * (yfft**2)
