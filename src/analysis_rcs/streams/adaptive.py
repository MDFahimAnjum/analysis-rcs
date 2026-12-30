from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_STATE = {
    0: "State 0",
    1: "State 1",
    2: "State 2",
    3: "State 3",
    4: "State 4",
    5: "State 5",
    6: "State 6",
    7: "State 7",
    8: "State 8",
    15: "No State",
}


def _as_records(jsonobj_adaptive: Any) -> list[dict]:
    if isinstance(jsonobj_adaptive, dict):
        if "AdaptiveUpdate" in jsonobj_adaptive:
            upd = jsonobj_adaptive["AdaptiveUpdate"]
            if isinstance(upd, list):
                return [{"AdaptiveUpdate": u} for u in upd]
            return [jsonobj_adaptive]
        return [jsonobj_adaptive]
    if isinstance(jsonobj_adaptive, list):
        return jsonobj_adaptive
    return []


def create_adaptive_table(jsonobj_adaptive: Any) -> pd.DataFrame:
    """Port of createAdaptiveTable.m."""
    records = _as_records(jsonobj_adaptive)
    kept: list[dict] = []
    for rec in records:
        upd = rec.get("AdaptiveUpdate") if isinstance(rec, dict) else None
        if upd is None:
            continue
        if isinstance(upd, list):
            # unexpected nested
            continue
        required = {
            "PacketGenTime",
            "Header",
            "CurrentAdaptiveState",
            "Ld0Status",
            "Ld1Status",
        }
        if not required.issubset(upd.keys()):
            continue
        kept.append(upd)
    if not kept:
        return pd.DataFrame()

    def col(name: str):
        return [u[name] for u in kept]

    headers = [u["Header"] for u in kept]
    ld0 = [u["Ld0Status"] for u in kept]
    ld1 = [u["Ld1Status"] for u in kept]

    data: dict[str, Any] = {
        "PacketGenTime": col("PacketGenTime"),
        "PacketRxUnixTime": col("PacketRxUnixTime"),
        "CurrentProgramAmplitudesInMilliamps": col("CurrentProgramAmplitudesInMilliamps"),
        "IsInHoldOffOnStartup": col("IsInHoldOffOnStartup"),
        "StateEntryCount": col("StateEntryCount"),
        "StateTime": col("StateTime"),
        "StimRateInHz": col("StimRateInHz"),
        "CurrentAdaptiveState": [_STATE.get(int(u["CurrentAdaptiveState"]), "No State") for u in kept],
        "Ld0DetectionStatus": [format(int(u["Ld0DetectionStatus"]), "08b") for u in kept],
        "Ld1DetectionStatus": [format(int(u["Ld1DetectionStatus"]), "08b") for u in kept],
        "PreviousAdaptiveState": [_STATE.get(int(u["PreviousAdaptiveState"]), "No State") for u in kept],
        "SensingStatus": [format(int(u["SensingStatus"]), "08b") for u in kept],
        "StimFlags": [format(int(u["StimFlags"]), "08b") for u in kept],
        "dataTypeSequence": [h["dataTypeSequence"] for h in headers],
        "systemTick": [h["systemTick"] for h in headers],
        "timestamp": [h["timestamp"]["seconds"] for h in headers],
        "Ld0_featureInputs": [s["featureInputs"] for s in ld0],
        "Ld0_fixedDecimalPoint": [s["fixedDecimalPoint"] for s in ld0],
        "Ld0_highThreshold": [s["highThreshold"] for s in ld0],
        "Ld0_lowThreshold": [s["lowThreshold"] for s in ld0],
        "Ld0_output": [s["output"] for s in ld0],
        "Ld1_featureInputs": [s["featureInputs"] for s in ld1],
        "Ld1_fixedDecimalPoint": [s["fixedDecimalPoint"] for s in ld1],
        "Ld1_highThreshold": [s["highThreshold"] for s in ld1],
        "Ld1_lowThreshold": [s["lowThreshold"] for s in ld1],
        "Ld1_output": [s["output"] for s in ld1],
    }
    return pd.DataFrame(data)
