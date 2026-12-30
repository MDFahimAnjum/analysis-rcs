from pathlib import Path

import pytest

from analysis_rcs import RcsDevice
from tests.paths import BENCHTOP_DEVICE


def benchtop_device_folder() -> Path:
    if not (BENCHTOP_DEVICE / "DeviceSettings.json").is_file():
        pytest.skip(f"Missing benchtop device folder (set RCS_TESTDATASETS): {BENCHTOP_DEVICE}")
    return BENCHTOP_DEVICE


@pytest.fixture(scope="session")
def device_folder() -> Path:
    return benchtop_device_folder()


@pytest.fixture(scope="session")
def benchtop_result(device_folder):
    return RcsDevice(device_folder).process()
