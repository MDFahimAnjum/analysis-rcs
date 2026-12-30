from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import pandas as pd

from analysis_rcs.json_io import load_json


def create_event_log_table(folder_path: Union[str, Path]) -> pd.DataFrame:
    """Port of createEventLogTable.m."""
    path = Path(folder_path) / "EventLog.json"
    if not path.is_file():
        return pd.DataFrame()
    event_log = load_json(path)
    if isinstance(event_log, dict):
        event_log = [event_log]
    if not event_log:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for rec in event_log:
        info = rec.get("RecordInfo") or {}
        ev = rec.get("Event") or {}
        rows.append(
            {
                "SessionId": info.get("SessionId"),
                "HostUnixTime": info.get("HostUnixTime"),
                "EventName": ev.get("EventName"),
                "EventType": ev.get("EventType"),
                "EventSubType": ev.get("EventSubType"),
                "UnixOnsetTime": ev.get("UnixOnsetTime"),
                "UnixOffsetTime": ev.get("UnixOffsetTime"),
            }
        )
    return pd.DataFrame(rows)
