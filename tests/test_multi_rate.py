import numpy as np
import pandas as pd

from analysis_rcs.timing.multi_rate import create_data_table_with_multiple_sampling_rates


def test_multi_rate_splits_and_converts_state_time(monkeypatch):
    captured_rates: list[float] = []

    def fake_assign(table, short_gaps, **kwargs):
        captured_rates.append(float(table["samplerate"].iloc[0]))
        return table

    monkeypatch.setattr("analysis_rcs.timing.multi_rate.assign_time", fake_assign)

    n = 10
    out = pd.DataFrame(
        {
            "PacketGenTime": np.arange(n, dtype=float) * 10.0,
            "StateTime": np.ones(n, dtype=float),
        }
    )
    settings = pd.DataFrame(
        {
            "timeStart": [0.0, 50.0],
            "timeStop": [40.0, 90.0],
        }
    )
    result = create_data_table_with_multiple_sampling_rates(
        [2.0, 5.0], settings, out, False
    )
    assert captured_rates == [2.0, 5.0]
    assert len(result) == 10
    np.testing.assert_allclose(result["StateTime"].iloc[:5].to_numpy(), 0.5)
    np.testing.assert_allclose(result["StateTime"].iloc[5:].to_numpy(), 0.2)


def test_multi_rate_uses_last_rate_when_no_overlap(monkeypatch):
    def fake_assign(table, short_gaps, **kwargs):
        return table

    monkeypatch.setattr("analysis_rcs.timing.multi_rate.assign_time", fake_assign)

    out = pd.DataFrame({"PacketGenTime": np.array([1000.0, 1010.0, 1020.0])})
    settings = pd.DataFrame(
        {
            "timeStart": [0.0, 10.0],
            "timeStop": [1.0, 11.0],
        }
    )
    result = create_data_table_with_multiple_sampling_rates(
        [2.0, 5.0], settings, out, False
    )
    assert result is not None
    np.testing.assert_allclose(result["samplerate"].to_numpy(), 5.0)
