"""Parity vs MATLAB analysis dumps (getPowerFromTimeDomain, calculateNewPower, hann, debug, anonymize)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_rcs import RcsDevice, hann_window
from tests.paths import DUMP_ROOT, POWER_CALC_DEVICE

_CASES = [
    ("testDataSets_Benchtop_ToTestPowerCalc", POWER_CALC_DEVICE),
]


def _dump(name: str) -> Path:
    d = DUMP_ROOT / name / "analysis"
    if not d.is_dir():
        pytest.skip(f"Missing MATLAB analysis dump: {d}")
    return d


def _assert_close(py: pd.Series, m: pd.Series, atol: float):
    aa = pd.to_numeric(py, errors="coerce").to_numpy(dtype=float)
    bb = pd.to_numeric(m, errors="coerce").to_numpy(dtype=float)
    assert aa.shape == bb.shape
    np.testing.assert_equal(np.isfinite(aa), np.isfinite(bb))
    np.testing.assert_allclose(aa, bb, rtol=0, atol=atol, equal_nan=True)


@pytest.mark.parametrize("L", [64, 256, 1024])
@pytest.mark.parametrize("pct,tag", [("100% Hann", "100pct_Hann"), ("50% Hann", "50pct_Hann"), ("25% Hann", "25pct_Hann")])
def test_hann_vs_matlab(L, pct, tag):
    path = _dump("testDataSets_Benchtop_ToTestPowerCalc") / "hann" / f"L{L}_{tag}.csv"
    if not path.is_file():
        pytest.skip(f"missing {path}")
    m = pd.read_csv(path, header=None).to_numpy(dtype=float).reshape(-1)
    np.testing.assert_allclose(hann_window(L, pct), m, rtol=0, atol=1e-15)


@pytest.mark.parametrize("name,device", _CASES, ids=[c[0] for c in _CASES])
def test_power_from_td_vs_matlab(name, device):
    dump = _dump(name)
    csv = dump / "combinedPowerTable_type1.csv"
    if not csv.is_file():
        pytest.skip(f"missing {csv}")
    if not Path(device).is_dir():
        pytest.skip(f"missing {device}")
    py, _ = RcsDevice(device).process().get_power_from_time_domain(calculation_type=1)
    m = pd.read_csv(csv)
    _assert_close(py["DerivedTimes"], m["DerivedTimes"], atol=1e-6)
    for b in range(1, 9):
        col = f"Power_Band{b}"
        _assert_close(py[col], m[col], atol=1e-7)


@pytest.mark.parametrize("name,device", _CASES, ids=[c[0] for c in _CASES])
def test_calculate_new_power_vs_matlab(name, device):
    dump = _dump(name)
    csv = dump / "newPower_8_12p2.csv"
    if not csv.is_file():
        pytest.skip(f"missing {csv}")
    if not Path(device).is_dir():
        pytest.skip(f"missing {device}")
    py, settings = RcsDevice(device).process().calculate_new_power(1, [8, 12.2])
    m = pd.read_csv(csv)
    _assert_close(py["calculatedPower"], m["calculatedPower"], atol=1e-7)
    bins = dump / "newPower_8_12p2_bins.txt"
    if bins.is_file():
        py_bins = settings["powerSettings"]["powerBands"].iloc[0]["powerBinsInHz"]
        assert py_bins == bins.read_text(encoding="utf-8").strip()


def test_custom_new_power_vs_matlab():
    dump = _dump("testDataSets_Benchtop_ToTestPowerCalc")
    csv = dump / "newPower_custom_20_23.csv"
    if not csv.is_file() or csv.stat().st_size < 20:
        pytest.skip("missing custom newPower dump")
    device = _CASES[0][1]
    result = RcsDevice(device).process()
    fft_cfg = dict(result.fft_settings["fftConfig"].iloc[0])
    fft_cfg.update({"interval": 50, "size": 256, "windowLoad": "100% Hann"})
    sr = float(np.asarray(result.fft_settings["TDsampleRates"].iloc[0], dtype=float).reshape(-1)[0])
    num_bins = 128
    bin_width = (sr / 2) / num_bins
    fft_bins = np.arange(num_bins) * bin_width + bin_width / 2
    py, _ = result.calculate_new_power(
        1,
        [20, 23],
        fft_settings=pd.DataFrame([{"TDsampleRates": [sr], "fftConfig": fft_cfg}]),
        power_settings={"fftConfig": fft_cfg, "powerBands": {"fftBins": fft_bins}},
    )
    m = pd.read_csv(csv)
    _assert_close(py["calculatedPower"], m["calculatedPower"], atol=1e-7)


@pytest.mark.parametrize("name,device", _CASES, ids=[c[0] for c in _CASES])
def test_debug_table_vs_matlab(name, device):
    dump = _dump(name)
    csv = dump / "debugTable.csv"
    if not csv.is_file():
        pytest.skip(f"missing {csv}")
    if not Path(device).is_dir():
        pytest.skip(f"missing {device}")
    py = RcsDevice(device).process(keep_timing_debug=True).combined_table_debug()
    m = pd.read_csv(csv)
    _assert_close(py["DerivedTime"], m["DerivedTime"], atol=1e-6)
    for col in m.columns:
        if col == "DerivedTime" or col not in py.columns:
            continue
        _assert_close(py[col], m[col], atol=1e-6)
