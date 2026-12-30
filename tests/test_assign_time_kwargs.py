import numpy as np
import pandas as pd

from analysis_rcs.timing.assign_time import assign_time


def _packet_table(*, packet_gen: np.ndarray) -> pd.DataFrame:
    n_packets = len(packet_gen)
    psz = 4
    n = n_packets * psz
    ts = np.full(n, np.nan)
    gen = np.full(n, np.nan)
    stick = np.full(n, np.nan)
    dts = np.full(n, np.nan)
    ts[psz - 1 :: psz] = np.arange(n_packets, dtype=float)
    gen[psz - 1 :: psz] = packet_gen
    stick[psz - 1 :: psz] = np.arange(n_packets, dtype=float) * 100.0
    dts[psz - 1 :: psz] = np.arange(n_packets, dtype=float)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "PacketGenTime": gen,
            "systemTick": stick,
            "dataTypeSequence": dts,
            "samplerate": np.full(n, 250.0),
            "packetsizes": np.full(n, float(psz)),
            "PacketRxUnixTime": gen.copy(),
            "key0": np.arange(n, dtype=float),
        }
    )


def test_time_difference_tol_rejects_outlier_when_tight():
    n_packets = 8
    packet_gen = 1_600_000_000_000.0 + np.arange(n_packets) * 16.0
    packet_gen[4] = packet_gen[0] + 5_000.0  # ~5 s vs ~64 ms of timestamps
    table = _packet_table(packet_gen=packet_gen)
    wide = assign_time(table, time_difference_tol_s=100.0)
    tight = assign_time(table, time_difference_tol_s=1.0)
    assert wide is not None and tight is not None
    assert len(tight) < len(wide)


def test_short_gap_kwarg_is_accepted_with_defaults():
    n_packets = 6
    packet_gen = 1_600_000_000_000.0 + np.arange(n_packets) * 16.0
    table = _packet_table(packet_gen=packet_gen)
    out = assign_time(table, short_gaps_system_tick=True, short_gap_s=6.0)
    assert out is not None
    assert "DerivedTime" in out.columns
    assert np.all(np.diff(out["DerivedTime"].to_numpy()) > 0)
