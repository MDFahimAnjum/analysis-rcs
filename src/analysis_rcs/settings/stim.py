from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import numpy as np
import pandas as pd

from analysis_rcs.json_io import load_json

_THERAPY = {
    0: "Off",
    1: "On",
    2: "Lead integrity test",
    3: "Transitioning to off",
    4: "Transitioning to active",
    5: "Transitioning to lead integrity test",
}
_GROUP = {0: "A", 1: "B", 2: "C", 3: "D"}


def convert_therapy_status(therapy_status: Any) -> str:
    try:
        return _THERAPY.get(int(therapy_status), "Unexpected")
    except (TypeError, ValueError):
        return "Unexpected"


def create_stim_settings_from_device_settings(
    folder_path: Union[str, Path],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Port of createStimSettingsFromDeviceSettings.m (active group / therapy on-off)."""
    records = load_json(Path(folder_path) / "DeviceSettings.json")
    if isinstance(records, dict):
        records = [records]
    first = records[0]
    host = first["RecordInfo"]["HostUnixTime"]

    anodes: list[list] = [[None] * 4 for _ in range(4)]
    cathodes: list[list] = [[None] * 4 for _ in range(4)]
    valid = np.zeros((4, 4), dtype=int)
    names: list[str] = []
    for i_group in range(4):
        group_key = f"TherapyConfigGroup{i_group}"
        group_name = {0: "GroupA", 1: "GroupB", 2: "GroupC", 3: "GroupD"}[i_group]
        programs = first[group_key]["programs"]
        if isinstance(programs, dict):
            programs = [programs]
        for i_prog in range(4):
            enabled = programs[i_prog]["isEnabled"]
            if enabled == 0:
                valid[i_group, i_prog] = 1
                names.append(f"{group_name}_program{i_prog + 1}")
                electrodes = programs[i_prog]["electrodes"]["electrodes"]
                if isinstance(electrodes, dict):
                    electrodes = [electrodes]
                temp_anode: list[int] = []
                temp_cathode: list[int] = []
                for i_el, el in enumerate(electrodes):
                    if el.get("isOff") == 0:
                        if el.get("electrodeType") == 1:
                            temp_anode.append(i_el)
                        elif el.get("electrodeType") == 0:
                            temp_cathode.append(i_el)
                anodes[i_group][i_prog] = temp_anode
                cathodes[i_group][i_prog] = temp_cathode
            else:
                valid[i_group, i_prog] = 0

    stim_meta = {
        "anodes": anodes,
        "cathodes": cathodes,
        "validPrograms": valid,
        "validProgramNames": names,
    }

    therapy = first["GeneralData"]["therapyStatusData"]
    active = _GROUP[therapy["activeGroup"]]
    status = therapy["therapyStatus"]
    rows = [
        {
            "HostUnixTime": host,
            "activeGroup": active,
            "therapyStatus": status,
            "therapyStatusDescription": convert_therapy_status(status),
        }
    ]
    prev_group, prev_status = active, status
    for rec in records:
        host = rec["RecordInfo"]["HostUnixTime"]
        gd = rec.get("GeneralData") or {}
        tsd = gd.get("therapyStatusData") or {}
        update_g = update_s = False
        if "activeGroup" in tsd:
            active = _GROUP.get(tsd["activeGroup"], active)
            if active != prev_group:
                update_g = True
        if "therapyStatus" in tsd:
            status = tsd["therapyStatus"]
            if status != prev_status:
                update_s = True
        if update_g or update_s:
            rows.append(
                {
                    "HostUnixTime": host,
                    "activeGroup": active,
                    "therapyStatus": status,
                    "therapyStatusDescription": convert_therapy_status(status),
                }
            )
            prev_group, prev_status = active, status
    return pd.DataFrame(rows), stim_meta
