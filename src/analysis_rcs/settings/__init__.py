"""DeviceSettings.json parsing (ports of createDeviceSettingsTable.m and helpers)."""

from analysis_rcs.settings.amp_gains import get_actual_amplifier_gains
from analysis_rcs.settings.codes import (
    convert_fft_codes,
    convert_metadata_codes,
    convert_td_codes,
)
from analysis_rcs.settings.device_settings import (
    create_device_settings_table,
    create_device_settings_table_from_records,
    power_sample_rates_hz,
)
from analysis_rcs.settings.adaptive_settings import (
    create_adaptive_settings_from_device_settings,
)
from analysis_rcs.settings.detector import convert_detector_codes
from analysis_rcs.settings.events import create_event_log_table
from analysis_rcs.settings.power_bands import get_fft_parameters, get_power_bands
from analysis_rcs.settings.stim import create_stim_settings_from_device_settings
from analysis_rcs.settings.stim_log import create_stim_settings_table, get_stim_parameters

__all__ = [
    "create_device_settings_table",
    "create_device_settings_table_from_records",
    "power_sample_rates_hz",
    "get_actual_amplifier_gains",
    "convert_metadata_codes",
    "convert_td_codes",
    "convert_fft_codes",
    "get_fft_parameters",
    "get_power_bands",
    "create_event_log_table",
    "create_stim_settings_from_device_settings",
    "create_stim_settings_table",
    "get_stim_parameters",
    "convert_detector_codes",
    "create_adaptive_settings_from_device_settings",
]
