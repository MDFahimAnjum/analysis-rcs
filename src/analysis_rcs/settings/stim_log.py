from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence, Union

import pandas as pd

from analysis_rcs.json_io import load_json
from analysis_rcs.settings.stim import _GROUP, convert_therapy_status


def get_stim_parameters(
    current_group_data: Mapping[str, Any],
    prior_group_data: MutableMapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Port of getStimParameters.m."""
    updated: dict[str, Any] = dict(prior_group_data or {})
    if "RateInHz" in current_group_data:
        updated["RateInHz"] = current_group_data["RateInHz"]

    amps = list(updated.get("ampInMilliamps", [None] * 4))
    pws = list(updated.get("pulseWidthInMicroseconds", [None] * 4))
    if len(amps) < 4:
        amps = amps + [None] * (4 - len(amps))
    if len(pws) < 4:
        pws = pws + [None] * (4 - len(pws))

    for i_prog in range(4):
        prog = current_group_data.get(f"program{i_prog}")
        if not isinstance(prog, dict):
            continue
        if "AmplitudeInMilliamps" in prog:
            amps[i_prog] = prog["AmplitudeInMilliamps"]
        if "PulseWidthInMicroseconds" in prog:
            pws[i_prog] = prog["PulseWidthInMicroseconds"]

    updated["ampInMilliamps"] = amps
    updated["pulseWidthInMicroseconds"] = pws
    return updated


def _electrode_string(contacts: Sequence[Any] | None, suffix: str) -> str:
    if not contacts:
        return ""
    parts: list[str] = []
    for contact in contacts:
        if contact is None:
            continue
        if int(contact) == 16:
            parts.append(f"c{suffix}")
        else:
            parts.append(f"{int(contact)}{suffix}")
    return "".join(parts)


def _stim_params_strings(
    active_group: str,
    groups: Mapping[str, dict[str, Any]],
    stim_meta: Mapping[str, Any],
) -> list[str]:
    group_map = {"A": 0, "B": 1, "C": 2, "D": 3}
    gi = group_map[active_group]
    current = groups[f"Group{active_group}"]
    anodes = stim_meta["anodes"][gi]
    cathodes = stim_meta["cathodes"][gi]
    out: list[str] = []
    rate = float(current["RateInHz"])
    for i_prog in range(4):
        amp = float(current["ampInMilliamps"][i_prog])
        if amp == 8.5:
            out.append("Disabled")
            continue
        anode_s = _electrode_string(anodes[i_prog], "+")
        cathode_s = _electrode_string(cathodes[i_prog], "-")
        pw = float(current["pulseWidthInMicroseconds"][i_prog])
        # MATLAB: sprintf('%s%s, %.1fmA, %0.fus, %.1fHz', ...)
        out.append(f"{anode_s}{cathode_s}, {amp:.1f}mA, {pw:.0f}us, {rate:.1f}Hz")
    return out


def create_stim_settings_table(
    folder_path: Union[str, Path],
    stim_meta_data: Mapping[str, Any],
) -> pd.DataFrame:
    """Port of createStimSettingsTable.m (StimLog.json)."""
    path = Path(folder_path) / "StimLog.json"
    if not path.is_file():
        return pd.DataFrame()

    stim_log = load_json(path)
    if isinstance(stim_log, dict):
        stim_log = [stim_log]
    if not stim_log:
        return pd.DataFrame()

    group_a: dict[str, Any] = {}
    group_b: dict[str, Any] = {}
    group_c: dict[str, Any] = {}
    group_d: dict[str, Any] = {}
    updated_group_a = updated_group_b = updated_group_c = updated_group_d = None
    updated_therapy_status = None
    updated_active_group = None
    rows: list[dict[str, Any]] = []

    for record_counter, current in enumerate(stim_log):
        updated_parameters: list[str] = []
        add_entry = False

        tsd = current.get("therapyStatusData") or {}
        if "therapyStatus" in tsd:
            therapy_status = tsd["therapyStatus"]
            if record_counter == 0 or therapy_status != updated_therapy_status:
                updated_therapy_status = therapy_status
                add_entry = True
                updated_parameters.append("therapyStatus")

        if "activeGroup" in tsd:
            active_group = _GROUP[int(tsd["activeGroup"])]
            if record_counter == 0 or active_group != updated_active_group:
                updated_active_group = active_group
                add_entry = True
                updated_parameters.append("activeGroup")

        if "TherapyConfigGroup0" in current:
            group_a = get_stim_parameters(current["TherapyConfigGroup0"], group_a)
            if record_counter == 0 or group_a != updated_group_a:
                updated_group_a = dict(group_a)
                updated_group_a["ampInMilliamps"] = list(group_a["ampInMilliamps"])
                updated_group_a["pulseWidthInMicroseconds"] = list(
                    group_a["pulseWidthInMicroseconds"]
                )
                add_entry = True
                updated_parameters.append("GroupA")

        if "TherapyConfigGroup1" in current:
            group_b = get_stim_parameters(current["TherapyConfigGroup1"], group_b)
            if record_counter == 0 or group_b != updated_group_b:
                updated_group_b = dict(group_b)
                updated_group_b["ampInMilliamps"] = list(group_b["ampInMilliamps"])
                updated_group_b["pulseWidthInMicroseconds"] = list(
                    group_b["pulseWidthInMicroseconds"]
                )
                add_entry = True
                updated_parameters.append("GroupB")

        if "TherapyConfigGroup2" in current:
            group_c = get_stim_parameters(current["TherapyConfigGroup2"], group_c)
            if record_counter == 0 or group_c != updated_group_c:
                updated_group_c = dict(group_c)
                updated_group_c["ampInMilliamps"] = list(group_c["ampInMilliamps"])
                updated_group_c["pulseWidthInMicroseconds"] = list(
                    group_c["pulseWidthInMicroseconds"]
                )
                add_entry = True
                updated_parameters.append("GroupC")

        if "TherapyConfigGroup3" in current:
            group_d = get_stim_parameters(current["TherapyConfigGroup3"], group_d)
            if record_counter == 0 or group_d != updated_group_d:
                updated_group_d = dict(group_d)
                updated_group_d["ampInMilliamps"] = list(group_d["ampInMilliamps"])
                updated_group_d["pulseWidthInMicroseconds"] = list(
                    group_d["pulseWidthInMicroseconds"]
                )
                add_entry = True
                updated_parameters.append("GroupD")

        if not add_entry:
            continue

        groups = {
            "GroupA": updated_group_a,
            "GroupB": updated_group_b,
            "GroupC": updated_group_c,
            "GroupD": updated_group_d,
        }
        stim_params = _stim_params_strings(updated_active_group, groups, stim_meta_data)
        rows.append(
            {
                "HostUnixTime": current["RecordInfo"]["HostUnixTime"],
                "activeGroup": updated_active_group,
                "therapyStatus": updated_therapy_status,
                "therapyStatusDescription": convert_therapy_status(updated_therapy_status),
                "GroupA": updated_group_a,
                "GroupB": updated_group_b,
                "GroupC": updated_group_c,
                "GroupD": updated_group_d,
                "stimParams_prog1": stim_params[0],
                "stimParams_prog2": stim_params[1],
                "stimParams_prog3": stim_params[2],
                "stimParams_prog4": stim_params[3],
                "updatedParameters": list(updated_parameters),
            }
        )

    return pd.DataFrame(rows)
