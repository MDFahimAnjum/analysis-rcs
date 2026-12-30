"""Parity vs MATLAB dumps for Analysis-rcs-data-master/testDataSets."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_rcs import RcsDevice
from tests.paths import DUMP_ROOT, TESTDATASETS_ROOT as TEST_ROOT

_CASES = [
    ("testDataSets_Benchtop_Simultaneous_RCS_and_DAQ_250Hz", "Benchtop/Simultaneous_RCS_and_DAQ/250Hz"),
    ("testDataSets_Benchtop_Simultaneous_RCS_and_DAQ_500Hz", "Benchtop/Simultaneous_RCS_and_DAQ/500Hz"),
    ("testDataSets_Benchtop_Simultaneous_RCS_and_DAQ_1000Hz", "Benchtop/Simultaneous_RCS_and_DAQ/1000Hz"),
    ("testDataSets_Benchtop_ToTestPowerCalc", "Benchtop/ToTestPowerCalc"),
]

_CACHE: dict[str, object] = {}


def _device(rel: str) -> Path:
    parent = TEST_ROOT / rel
    devices = sorted(parent.glob("Device*"))
    if not devices:
        pytest.skip(f"Missing testDataSets device: {parent}")
    return devices[0]


def _dump(name: str) -> Path:
    d = DUMP_ROOT / name
    if not d.is_dir():
        pytest.skip(f"Missing MATLAB dump: {d} (run tools/run_testdataset_dumps.py)")
    return d


def _process(name: str, rel: str):
    if name not in _CACHE:
        _CACHE[name] = RcsDevice(_device(rel)).process()
    return _CACHE[name]


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file() or path.stat().st_size < 20:
        pytest.skip(f"Missing/empty dump: {path}")
    return pd.read_csv(path)


def _assert_series(py: pd.Series, m: pd.Series, atol: float = 1e-9):
    np.testing.assert_allclose(
        py.to_numpy(dtype=float),
        m.to_numpy(dtype=float),
        rtol=0,
        atol=atol,
        equal_nan=True,
    )


@pytest.mark.parametrize("name,rel", _CASES, ids=[c[0] for c in _CASES])
def test_td_parity(name, rel):
    result = _process(name, rel)
    m = _read(_dump(name) / "timeDomainData.csv")
    assert len(result.time_domain) == len(m)
    _assert_series(result.time_domain["DerivedTime"], m["DerivedTime"], atol=1e-6)
    for col in ("key0", "key1", "key2", "key3"):
        _assert_series(result.time_domain[col], m[col])


@pytest.mark.parametrize("name,rel", _CASES, ids=[c[0] for c in _CASES])
def test_unified_parity(name, rel):
    result = _process(name, rel)
    path = _dump(name) / "unifiedDerivedTimes.csv"
    if not path.is_file():
        pytest.skip(f"Missing {path}")
    m = pd.read_csv(path, header=None).to_numpy(dtype=float).reshape(-1)
    np.testing.assert_allclose(
        np.asarray(result.unified_derived_times, dtype=float).reshape(-1),
        m,
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize("name,rel", _CASES, ids=[c[0] for c in _CASES])
def test_accel_power_parity(name, rel):
    result = _process(name, rel)
    dump = _dump(name)
    accel_m = _read(dump / "AccelData.csv")
    assert len(result.accel) == len(accel_m)
    _assert_series(result.accel["newDerivedTime"], accel_m["newDerivedTime"], atol=1e-6)
    for col in ("XSamples", "YSamples", "ZSamples"):
        _assert_series(result.accel[col], accel_m[col])

    power_m = _read(dump / "PowerData.csv")
    assert len(result.power) == len(power_m)
    _assert_series(result.power["newDerivedTime"], power_m["newDerivedTime"], atol=1e-6)
    for i in range(1, 9):
        col = f"Band{i}"
        if col in power_m.columns:
            _assert_series(result.power[col], power_m[col])


@pytest.mark.parametrize("name,rel", _CASES, ids=[c[0] for c in _CASES])
def test_fft_parity(name, rel):
    result = _process(name, rel)
    path = _dump(name) / "FFTData.csv"
    if not path.is_file() or path.stat().st_size < 20:
        assert result.fft is None or len(result.fft) == 0
        return
    m = pd.read_csv(path)
    assert result.fft is not None and len(result.fft) == len(m)
    _assert_series(result.fft["newDerivedTime"], m["newDerivedTime"], atol=1e-6)
    _assert_series(result.fft["Channel"], m["Channel"])
    _assert_series(result.fft["FftSize"], m["FftSize"])
    fft_cols = [c for c in m.columns if c.startswith("FftOutput_")]
    py_fft = np.vstack([np.asarray(v, dtype=float) for v in result.fft["FftOutput"]])
    np.testing.assert_allclose(py_fft, m[fft_cols].to_numpy(dtype=float), rtol=0, atol=1e-6)


@pytest.mark.parametrize("name,rel", _CASES, ids=[c[0] for c in _CASES])
def test_adaptive_parity(name, rel):
    result = _process(name, rel)
    path = _dump(name) / "AdaptiveData.csv"
    if not path.is_file() or path.stat().st_size < 20:
        assert result.adaptive is None or len(result.adaptive) == 0
        return
    m = pd.read_csv(path)
    assert result.adaptive is not None and len(result.adaptive) == len(m)
    _assert_series(result.adaptive["newDerivedTime"], m["newDerivedTime"], atol=1e-6)
    _assert_series(result.adaptive["StateTime"], m["StateTime"], atol=1e-9)
    _assert_series(result.adaptive["StimRateInHz"], m["StimRateInHz"])
    for col in (
        "Ld0_output",
        "Ld0_highThreshold",
        "Ld0_lowThreshold",
        "Ld1_output",
        "Ld1_highThreshold",
        "Ld1_lowThreshold",
    ):
        if col in m.columns:
            _assert_series(result.adaptive[col], m[col])
    assert list(result.adaptive["CurrentAdaptiveState"]) == list(m["CurrentAdaptiveState"])


@pytest.mark.parametrize("name,rel", _CASES, ids=[c[0] for c in _CASES])
def test_combined_parity(name, rel):
    result = _process(name, rel)
    include = ["time_domain", "accel", "power"]
    if result.fft is not None and len(result.fft) > 0:
        include.append("fft")
    if result.adaptive is not None and len(result.adaptive) > 0:
        include.append("adaptive")
    table = result.combined_table(include=include)
    m = _read(_dump(name) / "combinedDataTable.csv")
    assert len(table) == len(m)
    _assert_series(table["DerivedTime"], m["DerivedTime"], atol=1e-6)
    numeric = [
        "TD_key0",
        "TD_key1",
        "TD_key2",
        "TD_key3",
        "Accel_XSamples",
        "Accel_YSamples",
        "Accel_ZSamples",
        "Power_Band1",
        "Power_Band2",
        "Power_Band3",
        "Power_Band4",
        "FFT_Channel",
        "FFT_FftSize",
        "Adaptive_StateTime",
        "Adaptive_StimRateInHz",
        "Adaptive_Ld0_output",
    ]
    for col in numeric:
        if col in table.columns and col in m.columns:
            _assert_series(table[col], m[col], atol=1e-8)
