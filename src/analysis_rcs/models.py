from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from analysis_rcs.persist import (
    STREAM_NAMES,
    default_stream_include,
    load_result,
    save_result,
)

IncludeSpec = Union[None, Sequence[str], Mapping[str, Any]]


@dataclass
class RcsProcessedData:
    """Container for ProcessRCS-equivalent outputs."""

    device_folder: str
    unified_derived_times: Optional[np.ndarray] = None
    time_domain: Optional[pd.DataFrame] = None
    accel: Optional[pd.DataFrame] = None
    power: Optional[pd.DataFrame] = None
    fft: Optional[pd.DataFrame] = None
    adaptive: Optional[pd.DataFrame] = None
    time_domain_settings: Any = None
    power_settings: Any = None
    fft_settings: Any = None
    event_log: Any = None
    meta_data: Any = None
    stim_settings: Any = None
    stim_meta_data: Any = None
    stim_log_settings: Any = None
    detector_settings: Any = None
    adaptive_stim_settings: Any = None
    adaptive_embedded_runs_stim_settings: Any = None
    version_info: Any = None
    timing_debug: Optional[dict[str, pd.DataFrame]] = None
    power_from_td: Optional[pd.DataFrame] = None
    power_from_td_by_setting: Optional[pd.DataFrame] = None
    extras: dict = field(default_factory=dict)

    def _stream_map(self) -> dict[str, Optional[pd.DataFrame]]:
        return {
            "time_domain": self.time_domain,
            "accel": self.accel,
            "power": self.power,
            "fft": self.fft,
            "adaptive": self.adaptive,
        }

    def combined_table(
        self,
        include: Optional[Iterable[str]] = None,
    ) -> pd.DataFrame:
        from analysis_rcs.combine import create_combined_table

        if include is None:
            names = default_stream_include(self)
        else:
            names = list(include)
            extra = [n for n in names if n not in STREAM_NAMES]
            if extra:
                raise ValueError(
                    f"combined_table include must be stream names {STREAM_NAMES}, got {extra}"
                )
        stream_map = self._stream_map()
        streams = [stream_map[name] for name in names]
        if self.unified_derived_times is None:
            raise ValueError("No unified_derived_times; call process() first")
        return create_combined_table(streams, self.unified_derived_times, self.meta_data)

    def combined_table_debug(
        self,
        include: Optional[Iterable[str]] = None,
    ) -> pd.DataFrame:
        """Packet clocks on the unified grid (MATLAB ``createCombinedTable_debugTable``).

        Requires ``process(keep_timing_debug=True)``.
        """
        from analysis_rcs.combine import create_combined_table_debug

        if not self.timing_debug:
            raise ValueError(
                "combined_table_debug requires process(keep_timing_debug=True)"
            )
        if self.unified_derived_times is None:
            raise ValueError("No unified_derived_times; call process() first")
        return create_combined_table_debug(
            self.timing_debug,
            self.unified_derived_times,
            self.meta_data,
            include=list(include) if include is not None else None,
        )

    def get_power_from_time_domain(
        self,
        calculation_type: int = 1,
        *,
        combined: Optional[pd.DataFrame] = None,
    ) -> tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """Off-device power from TD using recording FFT/power settings.

        Port of ``getPowerFromTimeDomain``. ``calculation_type`` 1 uses the
        first power-settings row for the whole recording; 2 splits by settings
        segment and also returns ``power_from_td_by_setting``.
        """
        from analysis_rcs.analysis.power_from_td import get_power_from_time_domain

        if combined is None:
            combined = self.combined_table()
        if self.fft_settings is None or self.power_settings is None:
            raise ValueError("fft_settings and power_settings are required")
        table, by_setting = get_power_from_time_domain(
            combined,
            self.fft_settings,
            self.power_settings,
            self.meta_data or {},
            calculation_type=int(calculation_type),
        )
        self.power_from_td = table
        self.power_from_td_by_setting = by_setting
        return table, by_setting

    def calculate_new_power(
        self,
        channel: int,
        freq_band: Sequence[float],
        *,
        fft_settings: Any = None,
        power_settings: Any = None,
        combined: Optional[pd.DataFrame] = None,
        verbose: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """One TD channel, one ``[lo, hi]`` Hz band (MATLAB ``calculateNewPower``)."""
        from analysis_rcs.analysis.power_from_td import calculate_new_power

        if combined is None:
            combined = self.combined_table()
        fft_in = self.fft_settings if fft_settings is None else fft_settings
        ps_in = self.power_settings if power_settings is None else power_settings
        if fft_in is None or ps_in is None:
            raise ValueError("fft_settings and power_settings are required")
        return calculate_new_power(
            combined,
            fft_in,
            ps_in,
            self.meta_data or {},
            channel,
            freq_band,
            verbose=verbose,
        )

    def to_pandas(self) -> dict[str, pd.DataFrame]:
        """In-memory dict of present tables (pandas as the working format)."""
        out: dict[str, pd.DataFrame] = {}
        for name in STREAM_NAMES:
            frame = getattr(self, name)
            if frame is not None and len(frame) > 0:
                out[name] = frame
        if self.unified_derived_times is not None and np.size(self.unified_derived_times) > 0:
            out["unified_derived_times"] = pd.DataFrame(
                {"DerivedTime": np.asarray(self.unified_derived_times, dtype=float).reshape(-1)}
            )
        for name in (
            "time_domain_settings",
            "power_settings",
            "fft_settings",
            "event_log",
            "stim_settings",
            "stim_log_settings",
            "detector_settings",
            "adaptive_stim_settings",
            "adaptive_embedded_runs_stim_settings",
        ):
            frame = getattr(self, name)
            if isinstance(frame, pd.DataFrame) and len(frame) > 0:
                out[name] = frame
        if isinstance(self.meta_data, dict) and self.meta_data:
            out["meta_data"] = pd.json_normalize(self.meta_data)
        elif isinstance(self.meta_data, pd.DataFrame) and len(self.meta_data) > 0:
            out["meta_data"] = self.meta_data
        if isinstance(self.stim_meta_data, dict) and self.stim_meta_data:
            out["stim_meta_data"] = pd.json_normalize(self.stim_meta_data)
        elif isinstance(self.stim_meta_data, pd.DataFrame) and len(self.stim_meta_data) > 0:
            out["stim_meta_data"] = self.stim_meta_data
        if self.unified_derived_times is not None and default_stream_include(self):
            out["combined"] = self.combined_table()
        if self.timing_debug:
            for key, frame in self.timing_debug.items():
                if frame is not None and len(frame) > 0:
                    out[f"timing_debug_{key}"] = frame
            out["combined_debug"] = self.combined_table_debug()
        if self.power_from_td is not None and len(self.power_from_td) > 0:
            out["power_from_td"] = self.power_from_td
        if (
            self.power_from_td_by_setting is not None
            and len(self.power_from_td_by_setting) > 0
        ):
            out["power_from_td_by_setting"] = self.power_from_td_by_setting
        return out

    def report_power_bands(self) -> pd.DataFrame:
        """Last power-settings row: bands, TD labels, LD0/LD1 inputs."""
        from analysis_rcs.reports import report_power_bands

        return report_power_bands(self)

    def report_events(self) -> pd.DataFrame:
        """Event log without battery / implant-info rows; adds ``localTime``."""
        from analysis_rcs.reports import report_events

        return report_events(self)

    def report_stim_settings(self) -> pd.DataFrame:
        """Stim log with ``localTime``; drops Group A–D blobs and ``therapyStatus``."""
        from analysis_rcs.reports import report_stim_settings

        return report_stim_settings(self)

    def report_data_quality(
        self,
        channel: int = 1,
        *,
        gap_threshold_s: float = 6.0,
    ) -> dict[str, pd.DataFrame]:
        """TD packet-gap QC on ``key{channel-1}``."""
        from analysis_rcs.reports import report_data_quality

        return report_data_quality(self, channel, gap_threshold_s=gap_threshold_s)

    def save(
        self,
        format: str = "parquet",
        path: Union[str, Path, None] = None,
        include: IncludeSpec = None,
    ) -> Path:
        """Write processed tables. ``format`` is ``parquet`` (dir + JSON) or ``hdf5``."""
        return save_result(self, format=format, path=path, include=include)

    @classmethod
    def load(cls, path: Union[str, Path]) -> RcsProcessedData:
        return load_result(path)
