"""FFT parameter / power band helpers (ports of getFFTparameters.m, getPowerBands.m)."""
from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = ["get_fft_parameters", "get_power_bands"]


def _scalar_rate(rate: Any) -> float:
    arr = np.atleast_1d(np.asarray(rate, dtype=float)).reshape(-1)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan")
    if arr.size > 1:
        warnings.warn("multiple TD sample rates; using the first", stacklevel=3)
    return float(arr[0])


def get_fft_parameters(fft_config: Mapping[str, Any], td_sample_rate: Any) -> dict[str, Any]:
    """Port of getFFTparameters.m (FFT bin edges/centres in Hz)."""
    fft_size = fft_config["size"]
    fs = _scalar_rate(td_sample_rate)
    num_bins = fft_size // 2
    bin_width = (fs / 2) / num_bins

    # Medtronic hardware: first bin is centred at zero (not at binWidth/2)
    upper = np.arange(num_bins) * bin_width + bin_width / 2
    lower = upper - bin_width
    fft_bins = upper - bin_width / 2
    return {
        "numBins": num_bins,
        "binWidth": bin_width,
        "fftBins": fft_bins,
        "lower": lower,
        "upper": upper,
        "fftSize": fft_size,
    }


def get_power_bands(
    power_channels: Sequence[Mapping[str, Any]],
    fft_config: Mapping[str, Any],
    td_sample_rate: Any,
) -> dict[str, Any]:
    """Port of getPowerBands.m.

    Bands are ordered Ch1:band0, Ch1:band1, Ch2:band0, ... (8 bands).
    ``indices_BandStart_BandStop`` is (8, 2) and **1-based** like MATLAB
    (C# index + 1); it is converted to 0-based only when indexing arrays here.
    """
    params = get_fft_parameters(fft_config, td_sample_rate)

    unwrapped = []
    for i_chan in range(4):  # up to 4 bipolar pairs
        for i_band in range(2):  # up to 2 bands per pair
            unwrapped.append(
                [
                    power_channels[i_chan][f"band{i_band}Start"],
                    power_channels[i_chan][f"band{i_band}Stop"],
                ]
            )
    unwrapped = np.asarray(unwrapped, dtype=float) + 1  # C# 0-indexed -> MATLAB 1-indexed
    idx = unwrapped.astype(int) - 1  # back to 0-based for Python indexing

    bands_hz, bins_hz = [], []
    lower_bounds, upper_bounds = [], []
    for i_band in range(unwrapped.shape[0]):
        lo = params["lower"][idx[i_band, 0]]
        up = params["upper"][idx[i_band, 1]]
        lower_bounds.append(lo)
        upper_bounds.append(up)
        bands_hz.append(f"{lo:.2f}Hz-{up:.2f}Hz")
        lo_bin = params["fftBins"][idx[i_band, 0]]
        up_bin = params["fftBins"][idx[i_band, 1]]
        bins_hz.append(f"{lo_bin:.2f}Hz-{up_bin:.2f}Hz")

    return {
        "powerBandsInHz": bands_hz,
        "powerBinsInHz": bins_hz,
        "lowerBound": np.asarray(lower_bounds),
        "upperBound": np.asarray(upper_bounds),
        "fftSize": params["fftSize"],
        "fftBins": params["fftBins"],
        "indices_BandStart_BandStop": unwrapped,
        "binWidth": params["binWidth"],
        "TDsampleRate": td_sample_rate,
    }
