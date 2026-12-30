from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Union


def fix_malformed_json(json_string: str, simple: bool = True) -> str:
    """Port of fixMalformedJson.m (simple path)."""
    json_string = json_string.replace("INF", "Inf")
    num_open_squa = json_string.count("[")
    num_open_curl = json_string.count("{")
    num_close_curl = json_string.count("}")
    num_close_squa = json_string.count("]")

    if simple:
        if num_open_squa != num_close_squa and num_open_curl == num_close_curl:
            return json_string + "]"
        if num_open_squa != num_close_squa or num_open_curl != num_close_curl:
            missing = (
                "}" * max(num_open_curl - num_close_curl - 1, 0)
                + "]" * max(num_open_squa - num_close_squa - 1, 0)
                + "}]"
            )
            return json_string + missing
        return json_string
    raise NotImplementedError("Non-simple malformed JSON repair not implemented")


def unwrap_rcs_root(obj: Any) -> Any:
    """Unwrap common RC+S JSON envelope: [{RecordInfo, ...Data}] → dict."""
    if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
        return obj[0]
    return obj


def _parse_constant(token: str):
    mapping = {
        "NaN": float("nan"),
        "Infinity": float("inf"),
        "-Infinity": float("-inf"),
        "Inf": float("inf"),
        "-Inf": float("-inf"),
    }
    return mapping.get(token, token)


def load_json(path: Union[str, Path], *, fix: bool = True) -> Any:
    """Load an RC+S JSON file, optionally repairing malformed endings."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    if fix:
        text = fix_malformed_json(text)
    text = (
        text.replace(":Inf", ":Infinity")
        .replace(":-Inf", ":-Infinity")
        .replace(": Inf", ": Infinity")
        .replace(": -Inf", ": -Infinity")
        .replace(":NaN", ":NaN")
        .replace(": NaN", ": NaN")
    )
    return unwrap_rcs_root(json.loads(text, parse_constant=_parse_constant))
