"""Generate the MATLAB dumps that the benchtop parity tests read.

Each Device folder under the MATLAB ``testDataSets`` folder is dumped to
``<dump-root>/testDataSets_<relative_path>`` with ``dump_matlab_intermediates``.
``ToTestPowerCalc`` also gets an ``analysis/`` dump from ``dump_matlab_analysis``.

Usage:
    python tools/run_testdataset_dumps.py --testdatasets /path/to/Analysis-rcs-data/testDataSets --matlab-lib /path/to/Analysis-rcs-data/code
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
ANALYSIS_CASE = ("Benchtop", "ToTestPowerCalc")


def _env_path(name: str, default: Path) -> str:
    return os.environ.get(name) or str(default)


def _esc(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def discover(root: Path) -> list[tuple[str, tuple[str, ...], Path]]:
    """Return (dump name, relative parent parts, device folder) for each Device folder."""
    cases = []
    for device in sorted(root.rglob("Device*")):
        if device.is_dir():
            parts = device.parent.relative_to(root).parts
            cases.append(("testDataSets_" + "_".join(parts), parts, device))
    return cases


def run_dump(function: str, device: Path, out_dir: Path, matlab_lib: Path) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = (
        f"addpath('{_esc(TOOLS)}'); "
        f"{function}('{_esc(device)}','{_esc(out_dir)}','{_esc(matlab_lib)}');"
    )
    print(f"Running MATLAB batch...\n{cmd}", flush=True)
    return subprocess.run(["matlab", "-batch", cmd]).returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate MATLAB dumps for the benchtop parity tests.")
    parser.add_argument(
        "--testdatasets",
        default=_env_path("RCS_TESTDATASETS", PKG_ROOT / "testDataSets"),
        help="Path to Analysis-rcs-data/testDataSets (default: $RCS_TESTDATASETS)",
    )
    parser.add_argument(
        "--matlab-lib",
        default=_env_path("RCS_MATLAB_LIB", PKG_ROOT / "Analysis-rcs-data-master" / "code"),
        help="Path to Analysis-rcs-data/code (default: $RCS_MATLAB_LIB)",
    )
    parser.add_argument(
        "--dump-root",
        default=_env_path("RCS_MATLAB_DUMPS", PKG_ROOT / "matlab_dumps"),
        help="Output folder (default: $RCS_MATLAB_DUMPS or ./matlab_dumps)",
    )
    parser.add_argument("--only", help="Only dump datasets whose dump name contains this text")
    args = parser.parse_args()

    root = Path(args.testdatasets).resolve()
    matlab_lib = Path(args.matlab_lib).resolve()
    dump_root = Path(args.dump_root).resolve()
    if not root.is_dir():
        parser.error(f"testDataSets folder not found: {root} (set --testdatasets or RCS_TESTDATASETS)")
    if not matlab_lib.is_dir():
        parser.error(f"MATLAB code folder not found: {matlab_lib} (set --matlab-lib or RCS_MATLAB_LIB)")
    if shutil.which("matlab") is None:
        parser.error("'matlab' was not found on PATH")

    cases = [c for c in discover(root) if not args.only or args.only in c[0]]
    if not cases:
        parser.error(f"No matching Device folders under {root}")

    failed = []
    for name, parts, device in cases:
        print(f"==== Dumping {name} ====", flush=True)
        out_dir = dump_root / name
        jobs = [("dump_matlab_intermediates", out_dir)]
        if parts == ANALYSIS_CASE:
            jobs.append(("dump_matlab_analysis", out_dir / "analysis"))
        for function, target in jobs:
            if not run_dump(function, device, target, matlab_lib):
                print(f"FAILED {function} for {name}", flush=True)
                failed.append(f"{function} ({name})")

    if failed:
        print("Failed dumps: " + ", ".join(failed), flush=True)
        return 1
    print(f"Done. Output: {dump_root}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
