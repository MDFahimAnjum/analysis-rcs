from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import numpy as np
import pandas as pd

from analysis_rcs.json_io import load_json
from analysis_rcs.models import RcsProcessedData
from analysis_rcs.settings.device_settings import (
    create_device_settings_table,
    power_sample_rates_hz,
)
from analysis_rcs.settings.adaptive_settings import (
    create_adaptive_settings_from_device_settings,
)
from analysis_rcs.settings.events import create_event_log_table
from analysis_rcs.settings.power_bands import get_fft_parameters
from analysis_rcs.settings.stim import create_stim_settings_from_device_settings
from analysis_rcs.settings.stim_log import create_stim_settings_table
from analysis_rcs.streams.accel import create_accel_table
from analysis_rcs.streams.adaptive import create_adaptive_table
from analysis_rcs.streams.fft import create_fft_table
from analysis_rcs.streams.power import create_power_table
from analysis_rcs.streams.time_domain import create_time_domain_table
from analysis_rcs.timing.assign_time import assign_time
from analysis_rcs.timing.harmonize import harmonize_time_across_data_streams
from analysis_rcs.timing.matlab_colon import matlab_colon
from analysis_rcs.timing.multi_rate import create_data_table_with_multiple_sampling_rates

_DROP_NON_TD = [
    "DerivedTime",
    "timestamp",
    "systemTick",
    "PacketGenTime",
    "PacketRxUnixTime",
    "dataTypeSequence",
    "packetsizes",
]
_DROP_TD = [
    "timestamp",
    "systemTick",
    "PacketGenTime",
    "PacketRxUnixTime",
    "dataTypeSequence",
    "packetsizes",
]


def _fft_sample_rates_hz(fft_settings: pd.DataFrame) -> list[float]:
    rates: list[float] = []
    if fft_settings is None or len(fft_settings) == 0:
        return rates
    for _, row in fft_settings.iterrows():
        cfg = row.get("fftConfig")
        if not isinstance(cfg, dict) and not hasattr(cfg, "interval"):
            continue
        interval = cfg["interval"] if isinstance(cfg, dict) else cfg.interval
        rates.append(1.0 / (float(interval) / 1000.0))
    return rates


def _assign_constant_rate(table: pd.DataFrame, rate: float) -> pd.DataFrame:
    out = table.copy()
    out["samplerate"] = rate
    out["packetsizes"] = 1
    return out


_TD_DEBUG_COLS = ("DerivedTime", "timestamp", "systemTick", "PacketGenTime")
_NON_TD_DEBUG_COLS = (
    "newDerivedTime",
    "DerivedTime",
    "timestamp",
    "systemTick",
    "PacketGenTime",
)


def _timing_debug_frame(stream: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    present = [c for c in columns if c in stream.columns]
    return stream.loc[:, present].copy()


def _harmonize_stream(
    stream: Optional[pd.DataFrame],
    unified: np.ndarray,
    fs0: float,
    utc_offset: float,
    *,
    keep_timing_debug: bool = False,
    unified_step_ms: float | None = None,
) -> tuple[np.ndarray, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    if stream is None or len(stream) == 0:
        return unified, stream, None
    unified, new_times = harmonize_time_across_data_streams(
        unified,
        stream["DerivedTime"].to_numpy(),
        fs0,
        unified_step_ms=unified_step_ms,
    )
    stream = stream.copy()
    stream.insert(0, "newDerivedTime", new_times)
    local = pd.to_datetime(stream["newDerivedTime"] / 1000.0, unit="s", utc=True)
    if utc_offset:
        local = local + pd.to_timedelta(float(utc_offset), unit="h")
    stream.insert(0, "localTime", local.dt.tz_localize(None))
    debug = _timing_debug_frame(stream, _NON_TD_DEBUG_COLS) if keep_timing_debug else None
    drop = [c for c in _DROP_NON_TD if c in stream.columns]
    return unified, stream.drop(columns=drop), debug


class RcsDevice:
    """Idiomatic entry point for loading one RC+S Device folder."""

    def __init__(self, device_folder: Union[str, Path]):
        self.device_folder = Path(device_folder)
        if not self.device_folder.is_dir():
            raise FileNotFoundError(f"Device folder not found: {self.device_folder}")
        self._result: RcsProcessedData | None = None

    def process(
        self,
        *,
        short_gaps_system_tick: bool = False,
        keep_timing_debug: bool = False,
        time_difference_tol_s: float = 100.0,
        short_gap_s: float = 6.0,
        backward_packet_gen_ms: float = 500.0,
        system_tick_min_cutoff: float = 1000.0,
        unified_step_ms: float | None = None,
    ) -> RcsProcessedData:
        """Process JSON streams (MATLAB ProcessRCS equivalent).

        Timing kwargs default to the MATLAB ``assignTime`` / ``ProcessRCS``
        constants. ``process()`` does not write files; use
        :meth:`RcsProcessedData.save` (or :meth:`save`).
        """
        folder = self.device_folder
        short_gaps = bool(short_gaps_system_tick)
        assign_kwargs: dict[str, Any] = {
            "time_difference_tol_s": time_difference_tol_s,
            "short_gap_s": short_gap_s,
            "backward_packet_gen_ms": backward_packet_gen_ms,
            "system_tick_min_cutoff": system_tick_min_cutoff,
        }

        settings_path = folder / "DeviceSettings.json"
        if not settings_path.is_file():
            raise FileNotFoundError(f"No DeviceSettings.json file in {folder}")

        td_settings, power_settings, fft_settings, meta_data = create_device_settings_table(
            folder
        )
        try:
            stim_settings, stim_meta = create_stim_settings_from_device_settings(folder)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"Could not extract stimulation settings: {exc}", stacklevel=2)
            stim_settings, stim_meta = None, None

        stim_log_settings = None
        if (folder / "StimLog.json").is_file():
            if stim_meta is None:
                warnings.warn(
                    "StimLog.json present but stim meta unavailable; skipping StimLog table",
                    stacklevel=2,
                )
            else:
                try:
                    stim_log_settings = create_stim_settings_table(folder, stim_meta)
                except Exception as exc:  # noqa: BLE001
                    warnings.warn(f"Could not extract StimLog settings: {exc}", stacklevel=2)
                    stim_log_settings = None
        else:
            warnings.warn("No StimLog.json file", stacklevel=2)

        try:
            detector_settings, adaptive_stim_settings, adaptive_embedded = (
                create_adaptive_settings_from_device_settings(folder)
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Could not extract detector/adaptive stimulation settings: {exc}",
                stacklevel=2,
            )
            detector_settings = adaptive_stim_settings = adaptive_embedded = None

        event_log = None
        if (folder / "EventLog.json").is_file():
            event_log = create_event_log_table(folder)
        else:
            warnings.warn("No EventLog.json file", stacklevel=2)

        # --- Time domain ---
        td_path = folder / "RawDataTD.json"
        time_domain = None
        srates_td = None
        if td_path.is_file():
            json_td = load_json(td_path)
            if json_td.get("TimeDomainData"):
                out_td, srates_td = create_time_domain_table(json_td)
                time_domain = assign_time(out_td, short_gaps, **assign_kwargs)

        # --- Accel ---
        accel = None
        accel_path = folder / "RawDataAccel.json"
        if accel_path.is_file():
            try:
                json_accel = load_json(accel_path)
                if json_accel.get("AccelData"):
                    out_accel, _ = create_accel_table(json_accel)
                    accel = assign_time(out_accel, short_gaps, **assign_kwargs)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"Accelerometer data present but error when trying to process: {exc}",
                    stacklevel=2,
                )
                accel = None

        # --- Power ---
        power = None
        if (folder / "RawDataPower.json").is_file():
            try:
                out_power = create_power_table(folder)
                if out_power is not None and len(out_power) > 0:
                    rates = power_sample_rates_hz(power_settings)
                    if len(set(rates)) > 1:
                        power = create_data_table_with_multiple_sampling_rates(
                            rates, power_settings, out_power, short_gaps, **assign_kwargs
                        )
                    elif rates:
                        power = assign_time(
                            _assign_constant_rate(out_power, rates[0]),
                            short_gaps,
                            **assign_kwargs,
                        )
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"Power data present but error when trying to process: {exc}",
                    stacklevel=2,
                )
                power = None

        # --- FFT ---
        fft = None
        fft_path = folder / "RawDataFFT.json"
        if fft_path.is_file():
            try:
                json_fft = load_json(fft_path)
                if json_fft.get("FftData"):
                    out_fft = create_fft_table(json_fft)
                    if len(out_fft) > 0:
                        if len(fft_settings) > 0:
                            params = []
                            for i in range(len(fft_settings)):
                                cfg = fft_settings["fftConfig"].iloc[i]
                                td_rate = fft_settings["TDsampleRates"].iloc[i]
                                params.append(get_fft_parameters(cfg, td_rate))
                            fft_settings = fft_settings.copy()
                            fft_settings["fftParameters"] = params
                        rates = _fft_sample_rates_hz(fft_settings)
                        if len(set(rates)) > 1:
                            fft = create_data_table_with_multiple_sampling_rates(
                                rates, fft_settings, out_fft, short_gaps, **assign_kwargs
                            )
                        elif rates:
                            fft = assign_time(
                                _assign_constant_rate(out_fft, rates[0]),
                                short_gaps,
                                **assign_kwargs,
                            )
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"FFT data present but error when trying to process: {exc}",
                    stacklevel=2,
                )
                fft = None

        # --- Adaptive ---
        adaptive = None
        adaptive_path = folder / "AdaptiveLog.json"
        if adaptive_path.is_file():
            try:
                json_ad = load_json(adaptive_path)
                has_update = False
                if isinstance(json_ad, dict):
                    has_update = bool(json_ad.get("AdaptiveUpdate"))
                elif isinstance(json_ad, list) and json_ad:
                    has_update = bool(json_ad[0].get("AdaptiveUpdate"))
                if has_update:
                    out_ad = create_adaptive_table(json_ad)
                    if len(out_ad) > 0:
                        rates = _fft_sample_rates_hz(fft_settings)
                        if len(fft_settings) == 1 and rates:
                            out_ad = out_ad.copy()
                            interval_s = 1.0 / rates[0]
                            out_ad["StateTime"] = out_ad["StateTime"] * interval_s
                            adaptive = assign_time(
                                _assign_constant_rate(out_ad, rates[0]),
                                short_gaps,
                                **assign_kwargs,
                            )
                        elif len(set(rates)) > 1:
                            adaptive = create_data_table_with_multiple_sampling_rates(
                                rates, fft_settings, out_ad, short_gaps, **assign_kwargs
                            )
                        elif rates:
                            adaptive = assign_time(
                                _assign_constant_rate(out_ad, rates[0]),
                                short_gaps,
                                **assign_kwargs,
                            )
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"Adaptive data present but error when trying to process: {exc}",
                    stacklevel=2,
                )
                adaptive = None

        unified = None
        timing_debug: dict[str, pd.DataFrame] | None = {} if keep_timing_debug else None
        if time_domain is not None and len(time_domain) > 0 and srates_td is not None:
            fs0 = float(srates_td[0])
            step = float(unified_step_ms) if unified_step_ms is not None else 1000.0 / fs0
            unified = matlab_colon(
                float(time_domain["DerivedTime"].iloc[0]),
                step,
                float(time_domain["DerivedTime"].iloc[-1]),
            )
            utc_offset = meta_data.get("UTCoffset", 0)
            harm_kw = {
                "keep_timing_debug": keep_timing_debug,
                "unified_step_ms": unified_step_ms,
            }
            unified, accel, accel_dbg = _harmonize_stream(
                accel, unified, fs0, utc_offset, **harm_kw
            )
            unified, power, power_dbg = _harmonize_stream(
                power, unified, fs0, utc_offset, **harm_kw
            )
            unified, fft, fft_dbg = _harmonize_stream(
                fft, unified, fs0, utc_offset, **harm_kw
            )
            unified, adaptive, adaptive_dbg = _harmonize_stream(
                adaptive, unified, fs0, utc_offset, **harm_kw
            )
            if timing_debug is not None:
                if accel_dbg is not None:
                    timing_debug["accel"] = accel_dbg
                if power_dbg is not None:
                    timing_debug["power"] = power_dbg
                if fft_dbg is not None:
                    timing_debug["fft"] = fft_dbg
                if adaptive_dbg is not None:
                    timing_debug["adaptive"] = adaptive_dbg

            time_domain = time_domain.copy()
            if keep_timing_debug:
                timing_debug["time_domain"] = _timing_debug_frame(time_domain, _TD_DEBUG_COLS)
            local = pd.to_datetime(time_domain["DerivedTime"] / 1000.0, unit="s", utc=True)
            if utc_offset:
                local = local + pd.to_timedelta(float(utc_offset), unit="h")
            time_domain.insert(0, "localTime", local.dt.tz_localize(None))
            time_domain = time_domain.drop(columns=[c for c in _DROP_TD if c in time_domain.columns])
        else:
            warnings.warn("Time domain file is empty", stacklevel=2)

        if timing_debug is not None and not timing_debug:
            timing_debug = None

        result = RcsProcessedData(
            device_folder=str(folder),
            unified_derived_times=unified,
            time_domain=time_domain,
            accel=accel,
            power=power,
            fft=fft,
            adaptive=adaptive,
            time_domain_settings=td_settings,
            power_settings=power_settings,
            fft_settings=fft_settings,
            event_log=event_log,
            meta_data=meta_data,
            stim_settings=stim_settings,
            stim_meta_data=stim_meta,
            stim_log_settings=stim_log_settings,
            detector_settings=detector_settings,
            adaptive_stim_settings=adaptive_stim_settings,
            adaptive_embedded_runs_stim_settings=adaptive_embedded,
            timing_debug=timing_debug,
        )

        self._result = result
        return result

    def combined_table(self, include: Optional[Iterable[str]] = None):
        if self._result is None:
            self._result = self.process()
        return self._result.combined_table(include=include)

    def combined_table_debug(self, include: Optional[Iterable[str]] = None):
        if self._result is None:
            self._result = self.process(keep_timing_debug=True)
        return self._result.combined_table_debug(include=include)

    def get_power_from_time_domain(self, calculation_type: int = 1, **kwargs: Any):
        if self._result is None:
            self._result = self.process()
        return self._result.get_power_from_time_domain(
            calculation_type=calculation_type, **kwargs
        )

    def calculate_new_power(self, channel: int, freq_band, **kwargs: Any):
        if self._result is None:
            self._result = self.process()
        return self._result.calculate_new_power(channel, freq_band, **kwargs)

    def report_power_bands(self) -> pd.DataFrame:
        if self._result is None:
            self._result = self.process()
        return self._result.report_power_bands()

    def report_events(self) -> pd.DataFrame:
        if self._result is None:
            self._result = self.process()
        return self._result.report_events()

    def report_stim_settings(self) -> pd.DataFrame:
        if self._result is None:
            self._result = self.process()
        return self._result.report_stim_settings()

    def report_data_quality(self, channel: int = 1, **kwargs: Any):
        if self._result is None:
            self._result = self.process()
        return self._result.report_data_quality(channel, **kwargs)

    def save(self, **kwargs: Any):
        if self._result is None:
            self._result = self.process()
        return self._result.save(**kwargs)
