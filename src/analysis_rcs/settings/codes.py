"""Code -> human readable conversions for DeviceSettings.json.

Ports of convertMetadataCodes.m, convertTDcodes.m and convertFFTCodes.m.
Field names follow the MATLAB structs so downstream code can use them as-is.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

__all__ = [
    "convert_metadata_codes",
    "convert_td_codes",
    "convert_fft_codes",
]


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


# --------------------------------------------------------------------------
# convertMetadataCodes.m
# --------------------------------------------------------------------------
_SEX = {0: "Undefined", 1: "Male", 2: "Female", 3: "Intersex"}
_HANDEDNESS = {0: "Undefined", 1: "Right", 2: "Left", 3: "Ambidextrous"}
_LEADS = {
    0: "Undefined",
    1: "Medtronic 3387",
    2: "Medtronic 3389",
    3: "Medtronic 3391",
    4: "Medtronic Resume II strip",
    5: "Other",
}
_EXTENSIONS = {
    0: "Undefined",
    1: "Eight contacts on INS side to a single 4-contact connector on the lead side",
    2: "Eight contacts on the INS side, split to two 4-contact connectors on the lead side",
}
_LEAD_LOCATION = {0: "Undefined", 1: "Left hemisphere", 2: "Right hemisphere"}
_INS_LOCATION = {
    0: "Undefined",
    1: "Left chest",
    2: "Right chest",
    3: "Left abdomen",
    4: "Right abdomen",
    5: "Left back",
    6: "Right back",
    7: "Left buttock",
    8: "Right buttock",
    9: "Other",
}


def convert_metadata_codes(subject_info: Mapping[str, Any]) -> dict[str, Any]:
    """Port of convertMetadataCodes.m (SubjectInfo codes -> readable metaData)."""
    meta: dict[str, Any] = {}

    if "ID" in subject_info:
        meta["subjectID"] = subject_info["ID"]

    if "Sex" in subject_info and subject_info["Sex"] in _SEX:
        meta["patientGender"] = _SEX[subject_info["Sex"]]

    if "Handedness" in subject_info and subject_info["Handedness"] in _HANDEDNESS:
        meta["handedness"] = _HANDEDNESS[subject_info["Handedness"]]

    if "ImplantedLeads" in subject_info:
        meta["implantedLeads"] = [
            _LEADS.get(c) for c in _as_list(subject_info["ImplantedLeads"])
        ]

    if "Extensions" in subject_info:
        meta["extensions"] = [
            _EXTENSIONS.get(c) for c in _as_list(subject_info["Extensions"])
        ]

    if "LeadLocation" in subject_info:
        meta["leadLocations"] = [
            _LEAD_LOCATION.get(c) for c in _as_list(subject_info["LeadLocation"])
        ]

    if "LeadTargets" in subject_info:
        meta["leadTargets"] = subject_info["LeadTargets"]

    if "InsImplantLocation" in subject_info and subject_info["InsImplantLocation"] in _INS_LOCATION:
        meta["INSimplantLocation"] = _INS_LOCATION[subject_info["InsImplantLocation"]]

    if "ProgramNames" in subject_info:
        meta["stimProgramNames"] = subject_info["ProgramNames"]

    return meta


# --------------------------------------------------------------------------
# convertTDcodes.m
# --------------------------------------------------------------------------
_GAIN = {0: 500, 1: 1000, 2: 250, 4: 2000}
_HPF = {0: 8.5, 16: 1.2, 32: 3.3, 96: 8.6}
_LPF1 = {9: 450, 18: 100, 36: 50}
_LPF2 = {9: 100, 11: 160, 12: 350, 14: 1700}
_INPUT = {
    0: "Floating",
    1: "0",
    2: "1",
    4: "2",
    8: "3",
    16: "4",
    32: "5",
    64: "6",
    128: "7",
}
_SAMPLE_RATE = {0: 250, 1: 500, 2: 1000, 240: "Disabled"}


def _fmt_field(value: Any) -> str:
    """sprintf('%s' / '%d') depending on whether value is text or numeric."""
    if isinstance(value, str):
        return value
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def _convert_input(code: Any, chan_idx: int) -> str:
    out = _INPUT.get(code, "Unexpected")
    # TD chans 3 and 4 refer to the second lead: contacts 8-15 (no bridging assumed)
    if chan_idx > 2 and out not in ("Floating", "Unexpected"):
        out = str(int(out) + 8)
    return out


def convert_td_codes(td_data: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Port of convertTDcodes.m.

    ``td_data`` is ``SensingConfig.timeDomainChannels`` (list of dicts, one per
    channel). Returns a new list of dicts with coded values replaced and the
    extra fields ``chanOut`` and ``chanFullStr`` added.
    """
    if isinstance(td_data, Mapping):
        td_data = [td_data]
    out = [dict(ch) for ch in td_data]
    for i, ch in enumerate(out):
        chan_idx = i + 1
        src = td_data[i]
        ch["gain"] = _GAIN.get(src["gain"], "Unexpected")
        ch["hpf"] = _HPF.get(src["hpf"], "Unexpected")
        ch["lpf1"] = _LPF1.get(src["lpf1"], "Unexpected")
        ch["lpf2"] = _LPF2.get(src["lpf2"], "Unexpected")
        ch["minusInput"] = _convert_input(src["minusInput"], chan_idx)
        ch["plusInput"] = _convert_input(src["plusInput"], chan_idx)
        ch["sampleRate"] = _SAMPLE_RATE.get(src["sampleRate"], "Unexpected")
        ch["chanOut"] = f"+{ch['plusInput']}-{ch['minusInput']}"
        ch["chanFullStr"] = (
            f"{ch['chanOut']} LFP1-{_fmt_field(ch['lpf1'])} "
            f"LFP2-{_fmt_field(ch['lpf2'])} SR-{_fmt_field(ch['sampleRate'])}"
        )
    return out


# --------------------------------------------------------------------------
# convertFFTCodes.m
# --------------------------------------------------------------------------
_BAND_FORMATION = {
    8: "Shift7, throw away upper 7 bits",
    9: "Shift6, throw away upper 6 bits",
    10: "Shift5, throw away upper 5 bits",
    11: "Shift4, throw away upper 4 bits",
    12: "Shift3, throw away upper 3 bits",
    13: "Shift2, throw away upper 2 bits",
    14: "Shift1, throw away upper 1 bit",
    15: "Shift0, keep upper most 32 bits",
}
_FFT_SIZE = {0: 64, 1: 256, 3: 1024}
_FULL_FFT_BINS = {64: 32, 256: 128, 1024: 512}
_WINDOW_LOAD = {2: "100% Hann", 22: "50% Hann", 42: "25% Hann"}


def convert_fft_codes(fft_config: Mapping[str, Any]) -> dict[str, Any]:
    """Port of convertFFTCodes.m. Keeps all input fields (e.g. ``interval``)."""
    out = copy.deepcopy(dict(fft_config))

    out["bandFormationConfig"] = _BAND_FORMATION.get(
        fft_config["bandFormationConfig"], "Unexpected"
    )

    size = _FFT_SIZE.get(fft_config["size"], "Unexpected")
    out["size"] = size

    if fft_config["streamSizeBins"] == 0:
        # 0 indicates full FFT: number of bins depends on FFT size
        out["streamSizeBins"] = _FULL_FFT_BINS.get(size, "Unexpected")
    else:
        out["streamSizeBins"] = fft_config["streamSizeBins"]

    out["windowLoad"] = _WINDOW_LOAD.get(fft_config["windowLoad"], "Unexpected")
    return out
