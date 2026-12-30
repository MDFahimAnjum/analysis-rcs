"""Ports of getPowerFromTimeDomain.m and calculateNewPower.m."""
from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from analysis_rcs.analysis.hann import hann_window
from analysis_rcs.analysis.td_rcs import (
    rcs_band_power_windows,
    transform_td_to_rcs,
    window_starts,
)


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        return dict(obj)
    return dict(obj)


def _row_mapping(table: pd.DataFrame | Mapping[str, Any], index: int = 0) -> dict[str, Any]:
    if isinstance(table, pd.DataFrame):
        return table.iloc[int(index)].to_dict()
    return _as_dict(table)


def _amp_gain(meta_data: Mapping[str, Any], channel_1based: int) -> float:
    gains = meta_data.get("ampGains") or meta_data.get("amp_gains") or {}
    key = f"Amp{int(channel_1based)}"
    if key not in gains:
        raise KeyError(f"meta_data.ampGains missing {key}")
    return float(gains[key])


def _fft_config(fft_settings: pd.DataFrame | Mapping[str, Any], index: int = 0) -> dict[str, Any]:
    row = _row_mapping(fft_settings, index)
    cfg = row.get("fftConfig", row)
    return _as_dict(cfg)


def _td_sample_rate(fft_settings: pd.DataFrame | Mapping[str, Any], index: int = 0) -> float:
    row = _row_mapping(fft_settings, index)
    sr = row.get("TDsampleRates")
    if isinstance(sr, (list, tuple, np.ndarray)):
        sr = np.asarray(sr, dtype=float).reshape(-1)
        sr = sr[np.isfinite(sr)]
        if sr.size == 0:
            raise ValueError("fft_settings.TDsampleRates has no finite values")
        return float(sr[0])
    return float(sr)


def _read_fft_settings_from_power(
    power_settings: pd.DataFrame | Mapping[str, Any], inum_rec: int
) -> tuple[float, np.ndarray, np.ndarray, int]:
    """Port of getPowerFromTimeDomain/readFFTsettings — 1-based bin indices."""
    if isinstance(power_settings, pd.DataFrame):
        row = power_settings.iloc[int(inum_rec)]
        fft_cfg = _as_dict(row["fftConfig"])
        bands = _as_dict(row["powerBands"])
    else:
        ps = _as_dict(power_settings)
        fft_cfg = _as_dict(ps.get("fftConfig", ps))
        bands = _as_dict(ps.get("powerBands", ps))
    interval = float(fft_cfg["interval"])
    fft_size = int(fft_cfg["size"])
    idx = np.asarray(bands["indices_BandStart_BandStop"], dtype=float)
    if idx.ndim == 1:
        idx = idx.reshape(1, 2)
    bin_start = idx[:, 0].astype(int)
    bin_end = idx[:, 1].astype(int)
    return interval, bin_start, bin_end, fft_size


def _window_load(fft_settings: pd.DataFrame | Mapping[str, Any], index: int = 0) -> str:
    cfg = _fft_config(fft_settings, index)
    return str(cfg.get("windowLoad", "100% Hann"))


def _sliding_band_power(
    td_rcs: np.ndarray,
    *,
    fft_size: int,
    sample_rate_hz: float,
    interval_ms: float,
    window_load: str,
    assignments: Sequence[tuple[int, int, int]],
    n_out: int,
    n_bands: int = 8,
) -> np.ndarray:
    """assignments: list of (band_0based, bin_start_1based, bin_end_1based)."""
    L = int(fft_size)
    n = int(n_out)
    out = np.full((n, n_bands), np.nan)
    starts = window_starts(n, L, sample_rate_hz, interval_ms)
    if starts.size == 0:
        return out
    hann_win = hann_window(L, window_load)
    # sliding_window_view[i] is samples [i:i+L]; MATLAB last start is n-L-1
    all_windows = sliding_window_view(np.asarray(td_rcs, dtype=float).reshape(-1), L)
    windows = all_windows[starts]
    powers = rcs_band_power_windows(windows, hann_win, L)
    dest = starts + L - 1
    for band_i, b0, b1 in assignments:
        lo = int(b0) - 1
        hi = int(b1)  # exclusive 0-based; MATLAB binStart:binEnd inclusive
        out[dest, int(band_i)] = np.sum(powers[:, lo:hi], axis=1)
    return out


def _local_time_series(combined: pd.DataFrame) -> pd.Series:
    local = pd.to_datetime(combined["localTime"])
    if getattr(local.dt, "tz", None) is not None:
        local = local.dt.tz_convert(None)
    return local


def _segment_indices(
    combined: pd.DataFrame,
    power_settings: pd.DataFrame,
    meta_data: Mapping[str, Any],
    inum_rec: int,
) -> np.ndarray:
    n = len(combined)
    if len(power_settings) <= 1:
        return np.arange(n, dtype=int)
    utc = float(meta_data.get("UTCoffset", 0) or 0)
    t0 = float(power_settings["timeStart"].iloc[inum_rec])
    t1 = float(power_settings["timeStop"].iloc[inum_rec])
    local = _local_time_series(combined)
    start_local = pd.Timestamp(t0 / 1000.0, unit="s") + pd.to_timedelta(utc, unit="h")
    stop_local = pd.Timestamp(t1 / 1000.0, unit="s") + pd.to_timedelta(utc, unit="h")
    mask = (local >= start_local) & (local <= stop_local)
    return np.flatnonzero(mask.to_numpy())


def get_power_from_time_domain(
    combined: pd.DataFrame,
    fft_settings: pd.DataFrame | Mapping[str, Any],
    power_settings: pd.DataFrame,
    meta_data: Mapping[str, Any],
    calculation_type: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Port of ``getPowerFromTimeDomain``.

    ``calculation_type``:
      1 (default) — first power-settings row for the whole combined table.
      2 — one segment per ``power_settings`` row; also return per-segment table.
    """
    if int(calculation_type) not in (1, 2):
        raise ValueError("calculation_type must be 1 or 2")
    if not isinstance(power_settings, pd.DataFrame) or len(power_settings) == 0:
        raise ValueError("power_settings must be a non-empty DataFrame")
    ps = power_settings.copy().reset_index(drop=True)
    if int(calculation_type) == 1:
        ps = ps.iloc[:1].copy()

    n = len(combined)
    combined_power = pd.DataFrame(
        {
            "localTime": combined["localTime"].to_numpy(),
            "DerivedTimes": combined["DerivedTime"].to_numpy(dtype=float),
        }
    )
    for b in range(1, 9):
        combined_power[f"Power_Band{b}"] = np.full(n, np.nan)

    by_setting_parts: list[pd.DataFrame] = []
    window_load = _window_load(fft_settings, 0)
    sr = _td_sample_rate(fft_settings, 0)

    for inum_rec in range(len(ps)):
        idx = _segment_indices(combined, ps, meta_data, inum_rec)
        power_table = pd.DataFrame(
            {
                "localTime": combined["localTime"].to_numpy()[idx] if idx.size else [],
                "DerivedTimes": (
                    combined["DerivedTime"].to_numpy(dtype=float)[idx] if idx.size else []
                ),
            }
        )
        for b in range(1, 9):
            power_table[f"Power_Band{b}"] = np.full(len(idx), np.nan)

        if idx.size == 0:
            continue

        interval, bin_start, bin_end, fft_size = _read_fft_settings_from_power(ps, inum_rec)
        n_seg = int(idx.size)
        for c in range(1, 5):
            col = f"TD_key{c - 1}"
            if col not in combined.columns:
                continue
            keych = combined[col].to_numpy(dtype=float)[idx]
            td_rcs = transform_td_to_rcs(keych, _amp_gain(meta_data, c))
            b_odd, b_even = 2 * c - 1, 2 * c
            i_odd, i_even = 2 * c - 2, 2 * c - 1
            if i_even >= len(bin_start):
                continue
            assignments = [
                (b_odd - 1, int(bin_start[i_odd]), int(bin_end[i_odd])),
                (b_even - 1, int(bin_start[i_even]), int(bin_end[i_even])),
            ]
            bands = _sliding_band_power(
                td_rcs,
                fft_size=fft_size,
                sample_rate_hz=sr,
                interval_ms=interval,
                window_load=window_load,
                assignments=assignments,
                n_out=n_seg,
                n_bands=8,
            )
            power_table[f"Power_Band{b_odd}"] = bands[:, b_odd - 1]
            power_table[f"Power_Band{b_even}"] = bands[:, b_even - 1]

        if int(calculation_type) == 2 and len(ps) > 1:
            part = power_table.copy()
            part.insert(0, "Power Settings Change Number", inum_rec + 1)
            by_setting_parts.append(part)

        band_cols = [f"Power_Band{b}" for b in range(1, 9)]
        combined_power.iloc[idx, combined_power.columns.get_indexer(band_cols)] = power_table[
            band_cols
        ].to_numpy()

    if int(calculation_type) == 2:
        by_setting = (
            pd.concat(by_setting_parts, ignore_index=True) if by_setting_parts else pd.DataFrame()
        )
        return combined_power, by_setting
    return combined_power, None


def calculate_new_power(
    combined: pd.DataFrame,
    fft_settings: pd.DataFrame | Mapping[str, Any],
    power_settings: pd.DataFrame | Mapping[str, Any],
    meta_data: Mapping[str, Any],
    channel: int,
    freq_band: Sequence[float],
    *,
    verbose: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Port of ``calculateNewPower`` — one TD channel, one [lo, hi] Hz band.

    Uses the first row of ``fft_settings`` / ``power_settings``. ``channel`` is
    1–4. ``freq_band`` is ``[low_hz, high_hz]`` compared to ``fftBins`` with
    MATLAB's ``> lo`` and ``< hi``.
    """
    channel = int(channel)
    if channel < 1 or channel > 4:
        raise ValueError("channel must be 1..4")
    lo_hz, hi_hz = float(freq_band[0]), float(freq_band[1])

    if isinstance(fft_settings, pd.DataFrame):
        fft_settings_first = fft_settings.iloc[:1].copy()
    else:
        fft_settings_first = copy.deepcopy(_as_dict(fft_settings))

    if isinstance(power_settings, pd.DataFrame):
        ps = power_settings.iloc[:1].copy()
        bands = copy.deepcopy(_as_dict(ps["powerBands"].iloc[0]))
        fft_cfg_p = copy.deepcopy(_as_dict(ps["fftConfig"].iloc[0]))
    else:
        ps_map = copy.deepcopy(_as_dict(power_settings))
        bands = copy.deepcopy(_as_dict(ps_map.get("powerBands", ps_map)))
        fft_cfg_p = copy.deepcopy(_as_dict(ps_map.get("fftConfig", ps_map)))
        ps = None

    fft_bins = np.asarray(bands["fftBins"], dtype=float).reshape(-1)
    idx_a = np.flatnonzero(fft_bins > lo_hz)
    idx_b = np.flatnonzero(fft_bins < hi_hz)
    common = np.intersect1d(idx_a, idx_b, assume_unique=False)
    if common.size == 0:
        raise ValueError(f"no FFT bins strictly inside ({lo_hz}, {hi_hz}) Hz")
    bin_start_1 = int(common[0] + 1)  # MATLAB 1-based
    bin_end_1 = int(common[-1] + 1)
    bins_in_band = fft_bins[common]

    bands["indices_BandStart_BandStop"] = np.array([bin_start_1, bin_end_1], dtype=int)
    bands["powerBinsInHz"] = f"{bins_in_band[0]:.2f}Hz-{bins_in_band[-1]:.2f}Hz"
    bands["powerBandsInHz"] = []
    bands["lowerBound"] = []
    bands["upperBound"] = []

    if verbose:
        print("---")
        print("Calculating equivalent power based on input defined [TD channel (1..4)] and [Power Band]:")
        print(f"TD channel = {channel}")
        print(f"Power Band = {lo_hz}Hz-{hi_hz}Hz")
        print(f"Lower bin = {bins_in_band[0]} Hz")
        print(f"Upper bin = {bins_in_band[-1]}Hz")
        print(f"Total bins = {len(bins_in_band)}")
        print("---")

    fft_cfg = _fft_config(fft_settings_first, 0)
    interval = float(fft_cfg_p.get("interval", fft_cfg["interval"]))
    fft_size = int(fft_cfg_p.get("size", fft_cfg["size"]))
    sr = _td_sample_rate(fft_settings_first, 0)
    window_load = str(fft_cfg.get("windowLoad", "100% Hann"))

    col = f"TD_key{channel - 1}"
    if col not in combined.columns:
        raise KeyError(f"combined table missing {col}")
    keych = combined[col].to_numpy(dtype=float)
    td_rcs = transform_td_to_rcs(keych, _amp_gain(meta_data, channel))
    powers = _sliding_band_power(
        td_rcs,
        fft_size=fft_size,
        sample_rate_hz=sr,
        interval_ms=interval,
        window_load=window_load,
        assignments=[(0, bin_start_1, bin_end_1)],
        n_out=len(combined),
        n_bands=1,
    )

    new_power = pd.DataFrame(
        {
            "localTime": combined["localTime"].to_numpy(),
            "DerivedTimes": combined["DerivedTime"].to_numpy(dtype=float),
            "calculatedPower": powers[:, 0],
        }
    )

    if ps is not None:
        ps = ps.copy()
        ps.at[ps.index[0], "powerBands"] = bands
        ps.at[ps.index[0], "fftConfig"] = fft_cfg_p
        power_settings_out: Any = ps
    else:
        power_settings_out = {"fftConfig": fft_cfg_p, "powerBands": bands}

    new_settings: dict[str, Any] = {
        "metaData": meta_data,
        "tdChannel": channel,
        "bandLimits": [lo_hz, hi_hz],
        "powerSettings": power_settings_out,
        "fftSettings": fft_settings_first,
    }
    return new_power, new_settings
