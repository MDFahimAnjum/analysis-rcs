"""Optional on-disk fixtures. Missing folders make tests skip, not fail.

``RCS_TESTDATASETS`` points at the ``testDataSets`` folder of the MATLAB
Analysis-rcs-data repository. ``RCS_MATLAB_DUMPS`` points at the output of
``tools/run_testdataset_dumps.py``.
"""
from __future__ import annotations

import os
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw) if raw else default


DUMP_ROOT = _env_path("RCS_MATLAB_DUMPS", PKG_ROOT / "matlab_dumps")
TESTDATASETS_ROOT = _env_path("RCS_TESTDATASETS", PKG_ROOT / "testDataSets")

POWER_CALC_DEVICE = (
    TESTDATASETS_ROOT / "Benchtop" / "ToTestPowerCalc" / "DeviceNPC700378H"
)

# Fixed benchtop recording used by the integration tests.
BENCHTOP_DEVICE = POWER_CALC_DEVICE
