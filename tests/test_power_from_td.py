import numpy as np
import pandas as pd
import pytest

from analysis_rcs import RcsDevice, RcsProcessedData
from analysis_rcs.analysis.hann import hann_window
from analysis_rcs.analysis.power_from_td import calculate_new_power, get_power_from_time_domain
from analysis_rcs.analysis.td_rcs import (
    rcs_band_power,
    transform_td_to_rcs,
    window_hop,
    window_starts,
)
from tests.paths import POWER_CALC_DEVICE as POWER_CALC_FOLDER


def _matlab_like_band(
    td_rcs: np.ndarray,
    *,
    fft_size: int,
    sample_rate_hz: float,
    interval_ms: float,
    window_load: str,
    bin_start_1: int,
    bin_end_1: int,
) -> np.ndarray:
    """Line-for-line getPowerFromTimeDomain inner loop (one band)."""
    n = td_rcs.size
    L = int(fft_size)
    hop = window_hop(L, sample_rate_hz, interval_ms)
    overlap = 1.0 - (sample_rate_hz * interval_ms / 1e3 / {64: 62, 256: 250, 1024: 1000}[L])
    total = int(np.ceil(n / L / (1.0 - overlap)))
    hann_win = hann_window(L, window_load)
    out = np.full(n, np.nan)
    stime = 0  # 0-based; MATLAB stime starts at 1
    for _ in range(total):
        if stime + L < n:  # MATLAB stime+L <= n with 1-based stime
            spec = rcs_band_power(td_rcs[stime : stime + L], hann_win, L)
            out[stime + L - 1] = np.sum(spec[bin_start_1 - 1 : bin_end_1])
        stime += hop
    return out


def _synthetic_combined(n: int = 2000, sr: float = 250.0, hz: float = 20.0) -> pd.DataFrame:
    t = np.arange(n, dtype=float)
    x = np.sin(2.0 * np.pi * hz * t / sr)
    derived = 1_600_000_000_000.0 + t * (1000.0 / sr)
    local = pd.to_datetime(derived / 1000.0, unit="s")
    return pd.DataFrame(
        {
            "localTime": local,
            "DerivedTime": derived,
            "TD_key0": x,
            "TD_key1": x * 0.1,
            "TD_key2": np.zeros(n),
            "TD_key3": np.zeros(n),
        }
    )


def _synthetic_settings(sr: float = 250.0, interval: float = 50.0, fft_size: int = 256):
    num_bins = fft_size // 2
    bin_width = (sr / 2) / num_bins
    fft_bins = np.arange(num_bins) * bin_width  # device: first bin centred at 0
    # 8 bands: ch1 two bands around 20 Hz, rest dummy
    idx = np.ones((8, 2), dtype=int)
    # bins strictly inside (18, 22)
    inside = np.flatnonzero((fft_bins > 18.0) & (fft_bins < 22.0))
    idx[0, :] = [inside[0] + 1, inside[-1] + 1]
    idx[1, :] = [inside[0] + 1, inside[-1] + 1]
    fft_cfg = {"interval": interval, "size": fft_size, "windowLoad": "100% Hann"}
    bands = {
        "fftBins": fft_bins,
        "indices_BandStart_BandStop": idx,
        "powerBinsInHz": [f"{fft_bins[inside[0]]:.2f}Hz-{fft_bins[inside[-1]]:.2f}Hz"] * 8,
        "powerBandsInHz": [],
        "lowerBound": [],
        "upperBound": [],
    }
    fft_settings = pd.DataFrame([{"TDsampleRates": [sr], "fftConfig": fft_cfg}])
    power_settings = pd.DataFrame(
        [{"fftConfig": fft_cfg, "powerBands": bands, "timeStart": 0.0, "timeStop": 1e20}]
    )
    meta = {"UTCoffset": 0, "ampGains": {"Amp1": 255, "Amp2": 255, "Amp3": 255, "Amp4": 255}}
    return fft_settings, power_settings, meta, idx[0]


def test_get_power_matches_matlab_inner_loop():
    combined = _synthetic_combined()
    fft_settings, power_settings, meta, band0 = _synthetic_settings()
    table, by_setting = get_power_from_time_domain(
        combined, fft_settings, power_settings, meta, calculation_type=1
    )
    assert by_setting is None
    assert list(table.columns[:2]) == ["localTime", "DerivedTimes"]
    td_rcs = transform_td_to_rcs(combined["TD_key0"].to_numpy(), 255)
    ref = _matlab_like_band(
        td_rcs,
        fft_size=256,
        sample_rate_hz=250.0,
        interval_ms=50.0,
        window_load="100% Hann",
        bin_start_1=int(band0[0]),
        bin_end_1=int(band0[1]),
    )
    np.testing.assert_allclose(table["Power_Band1"].to_numpy(), ref, rtol=1e-12, atol=1e-9)
    starts = window_starts(len(combined), 256, 250.0, 50.0)
    dest = starts + 256 - 1
    assert np.isfinite(table["Power_Band1"].to_numpy()[dest]).all()
    mask = np.ones(len(combined), dtype=bool)
    mask[dest] = False
    assert np.isnan(table["Power_Band1"].to_numpy()[mask]).all()


def test_calculate_new_power_uses_strict_hz_bins():
    combined = _synthetic_combined()
    fft_settings, power_settings, meta, _ = _synthetic_settings()
    new_power, new_settings = calculate_new_power(
        combined, fft_settings, power_settings, meta, 1, [8, 12.2]
    )
    assert "calculatedPower" in new_power.columns
    assert new_settings["tdChannel"] == 1
    assert new_settings["bandLimits"] == [8.0, 12.2]
    bins = np.asarray(power_settings["powerBands"].iloc[0]["fftBins"])
    inside = bins[(bins > 8.0) & (bins < 12.2)]
    idx = np.asarray(new_settings["powerSettings"]["powerBands"].iloc[0]["indices_BandStart_BandStop"])
    assert int(idx[0]) == int(np.flatnonzero(bins > 8.0)[0] + 1)
    assert new_settings["powerSettings"]["powerBands"].iloc[0]["powerBinsInHz"] == (
        f"{inside[0]:.2f}Hz-{inside[-1]:.2f}Hz"
    )
    assert np.isfinite(new_power["calculatedPower"]).sum() > 0


def test_save_power_from_td_include(tmp_path, benchtop_result):
    result = benchtop_result
    dest = tmp_path / "ptd"
    result.save(format="parquet", path=dest, include=["power_from_td", "meta_data"])
    assert (dest / "power_from_td.parquet").is_file()
    loaded = RcsProcessedData.load(dest)
    assert loaded.power_from_td is not None
    assert "Power_Band1" in loaded.power_from_td.columns
    assert loaded.power_from_td["Power_Band1"].notna().any()


def test_combined_table_rejects_power_from_td_as_stream(benchtop_result):
    result = benchtop_result
    with pytest.raises(ValueError, match="stream names"):
        result.combined_table(include=["power_from_td"])


def test_combined_table_debug_packet_clocks(device_folder):
    folder = device_folder
    result = RcsDevice(folder).process(keep_timing_debug=True)
    dbg = result.combined_table_debug()
    assert "localTime" in dbg.columns
    assert "DerivedTime" in dbg.columns
    assert "TD_systemTick" in dbg.columns
    assert "TD_timestamp" in dbg.columns
    assert "TD_PacketGenTime" in dbg.columns
    assert dbg["TD_systemTick"].notna().any()
    td = result.timing_debug["time_domain"]
    assert dbg["TD_systemTick"].notna().sum() == td["systemTick"].notna().sum()
    if result.accel is not None and len(result.accel) > 0:
        assert "Accel_systemTick" in dbg.columns
    with pytest.raises(ValueError, match="keep_timing_debug"):
        RcsDevice(folder).process().combined_table_debug()


@pytest.mark.skipif(not (POWER_CALC_FOLDER / "DeviceSettings.json").is_file(), reason="ToTestPowerCalc missing")
def test_to_test_power_calc_folder():
    result = RcsDevice(POWER_CALC_FOLDER).process()
    table, _ = result.get_power_from_time_domain(calculation_type=2)
    assert "Power_Band1" in table.columns
    new_power, _ = result.calculate_new_power(1, [8, 12.2])
    assert new_power["calculatedPower"].notna().any() or len(new_power) > 0
