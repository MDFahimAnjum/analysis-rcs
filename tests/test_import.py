def test_import_package():
    import analysis_rcs

    assert analysis_rcs.__version__ == "0.1.0"
    assert hasattr(analysis_rcs, "RcsDevice")


def test_rcs_device_requires_existing_folder(tmp_path):
    from analysis_rcs import RcsDevice
    import pytest

    with pytest.raises(FileNotFoundError):
        RcsDevice(tmp_path / "missing")
