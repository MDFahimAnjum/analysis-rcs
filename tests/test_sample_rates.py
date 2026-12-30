import numpy as np

from analysis_rcs.streams.sample_rates import get_sample_rate, get_sample_rate_acc


def test_get_sample_rate_codes():
    assert np.allclose(get_sample_rate([0, 1, 2]), [250, 500, 1000])


def test_get_sample_rate_acc_codes():
    out = get_sample_rate_acc([0, 1, 2, 3, 4, 255])
    assert np.allclose(out[:5], [65.104, 32.552, 16.276, 8.138, 4.069])
    assert np.isnan(out[5])
