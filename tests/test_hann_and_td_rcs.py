import numpy as np
import pytest

from analysis_rcs.analysis.hann import hann_window
from analysis_rcs.analysis.td_rcs import (
    FP_READ_UNITS_VALUE,
    transform_td_to_rcs,
    window_hop,
    window_starts,
)


def test_hann_100_percent_matches_formula():
    L = 256
    n = np.arange(L, dtype=float)
    expected = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / (L - 1)))
    np.testing.assert_allclose(hann_window(L, "100% Hann"), expected)


def test_hann_50_and_25_length_and_flat_top():
    L = 256
    w50 = hann_window(L, "50% Hann")
    w25 = hann_window(L, "25% Hann")
    w100 = hann_window(L, "100% Hann")
    assert w50.shape == (L,)
    assert w25.shape == (L,)
    assert w50.max() == pytest.approx(1.0)
    assert w25.max() == pytest.approx(1.0)
    assert np.mean(w50 == 1.0) > np.mean(w100 == 1.0)
    assert np.mean(w25 == 1.0) > np.mean(w50 == 1.0)


def test_hann_rejects_unknown():
    with pytest.raises(ValueError, match="unsupported"):
        hann_window(64, "Unexpected")


def test_transform_td_to_rcs_mean_removed():
    x = np.array([1.0, 2.0, 3.0, np.nan, 4.0])
    amp = 255.0
    out = transform_td_to_rcs(x, amp)
    finite = np.array([1.0, 2.0, 3.0, 4.0])
    centered = finite - finite.mean()
    gain = 250.0 * (amp / 255.0)
    expected = centered * (gain * FP_READ_UNITS_VALUE) / (1000.0 * 1.2)
    np.testing.assert_allclose(out[np.isfinite(out)], expected)
    assert np.isnan(out[3])


def test_window_hop_device_sizes():
    # 256-pt FFT, 250 Hz, 500 ms interval → overlap 0.5, hop 128
    assert window_hop(256, 250.0, 500.0) == 128
    # 50 ms interval → overlap 0.95, hop 12
    assert window_hop(256, 250.0, 50.0) == 12
    assert window_hop(1024, 250.0, 1000.0) == 256
    assert window_hop(64, 250.0, 100.0) == 25


def test_window_starts_matches_matlab_stime_plus_l():
    n, L, hop = 1000, 256, 128
    starts = window_starts(n, 256, 250.0, 500.0)
    assert starts[0] == 0
    assert np.all(np.diff(starts) == hop)
    # MATLAB: stime + L <= n  (1-based) → last start <= n - L - 1
    assert starts[-1] + L < n
    assert starts[-1] + L - 1 == starts[-1] + 255
