import json
from pathlib import Path

import pandas as pd
import pytest

from analysis_rcs import RcsDevice, RcsProcessedData
from analysis_rcs.persist import available_names


@pytest.fixture(scope="module")
def processed(device_folder):
    return RcsDevice(device_folder).process()


@pytest.fixture(scope="module")
def processed_debug(device_folder):
    return RcsDevice(device_folder).process(keep_timing_debug=True)


def test_timing_debug_default_is_none(processed):
    assert processed.timing_debug is None
    assert "timestamp" not in processed.time_domain.columns
    assert "systemTick" not in processed.time_domain.columns
    assert "PacketGenTime" not in processed.time_domain.columns


def test_timing_debug_keeps_packet_clocks(processed_debug):
    assert processed_debug.timing_debug is not None
    td = processed_debug.timing_debug["time_domain"]
    for col in ("DerivedTime", "timestamp", "systemTick", "PacketGenTime"):
        assert col in td.columns
    assert "timestamp" not in processed_debug.time_domain.columns
    assert len(td) == len(processed_debug.time_domain)
    if processed_debug.accel is not None and len(processed_debug.accel) > 0:
        acc = processed_debug.timing_debug["accel"]
        assert "newDerivedTime" in acc.columns
        assert "DerivedTime" in acc.columns


def test_to_pandas_keys(processed):
    frames = processed.to_pandas()
    assert "time_domain" in frames
    assert "unified_derived_times" in frames
    assert "combined" in frames
    assert "timing_debug_time_domain" not in frames
    assert list(frames["unified_derived_times"].columns) == ["DerivedTime"]
    assert "FFT_" not in "".join(processed.combined_table(include=["time_domain"]).columns)


def test_combined_table_default_includes_present_streams(processed):
    table = processed.combined_table()
    assert "TD_key0" in table.columns
    if processed.accel is not None and len(processed.accel) > 0:
        assert "Accel_XSamples" in table.columns
    if processed.power is not None and len(processed.power) > 0:
        assert "Power_Band1" in table.columns


def test_power_from_td_not_in_default_save(processed, tmp_path):
    processed.save(format="parquet", path=tmp_path / "plain")
    assert not (tmp_path / "plain" / "power_from_td.parquet").exists()


def test_save_parquet_roundtrip(processed, tmp_path, monkeypatch):
    dest = tmp_path / "pq"
    written = processed.save(format="parquet", path=dest)
    assert written == dest
    assert (dest / "manifest.json").is_file()
    assert (dest / "time_domain.parquet").is_file()
    manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
    assert "time_domain" in manifest["include"]
    loaded = RcsProcessedData.load(dest)
    pd.testing.assert_series_equal(
        loaded.time_domain["DerivedTime"].reset_index(drop=True),
        processed.time_domain["DerivedTime"].reset_index(drop=True),
        check_names=False,
    )
    assert loaded.meta_data is not None


def test_save_include_subset(processed, tmp_path):
    dest = tmp_path / "subset"
    processed.save(format="parquet", path=dest, include=["time_domain", "meta_data"])
    names = {p.name for p in dest.glob("*")}
    assert "time_domain.parquet" in names
    assert "meta_data.json" in names
    assert "accel.parquet" not in names
    assert "combined.parquet" not in names


def test_save_column_subset(processed, tmp_path):
    dest = tmp_path / "cols"
    processed.save(
        format="parquet",
        path=dest,
        include={"time_domain": ["DerivedTime", "key0"]},
    )
    loaded = pd.read_parquet(dest / "time_domain.parquet")
    assert list(loaded.columns) == ["DerivedTime", "key0"]


def test_save_hdf5_roundtrip(processed, tmp_path):
    dest = tmp_path / "out.h5"
    written = processed.save(format="hdf5", path=dest)
    assert written == dest
    loaded = RcsProcessedData.load(dest)
    pd.testing.assert_series_equal(
        loaded.time_domain["DerivedTime"].reset_index(drop=True),
        processed.time_domain["DerivedTime"].reset_index(drop=True),
        check_names=False,
    )


def test_save_default_output_dir(processed, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dest = processed.save(format="parquet")
    device_name = Path(processed.device_folder).name
    assert dest == tmp_path / "Output" / device_name
    assert dest.is_dir()
    hdf = processed.save(format="hdf5")
    assert hdf == tmp_path / "Output" / f"{device_name}.h5"
    assert hdf.is_file()


def test_timing_debug_saved_only_when_present(processed, processed_debug, tmp_path):
    processed.save(format="parquet", path=tmp_path / "plain")
    assert not (tmp_path / "plain" / "timing_debug").exists()
    processed_debug.save(format="parquet", path=tmp_path / "dbg")
    assert (tmp_path / "dbg" / "timing_debug" / "time_domain.parquet").is_file()
    loaded = RcsProcessedData.load(tmp_path / "dbg")
    assert loaded.timing_debug is not None
    assert "time_domain" in loaded.timing_debug


def test_available_names_matches_save_default(processed):
    names = available_names(processed)
    assert "time_domain" in names
    assert "combined" in names
    assert "timing_debug" not in names
