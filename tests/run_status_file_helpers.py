"""Shared readers of a parsed run_status.json, used by the run status tests and the cancel tests.

Each helper turns a missing or malformed value into a failed assertion that names the file and the value.
"""

from datetime import datetime

STATUS_FILE = "run_status.json"


def stage_entry(status: dict, stage: str) -> dict:
    """The one entry of the stages key named stage; a failed assertion when there is not exactly one."""
    entries = [entry for entry in status.get("stages", []) if entry.get("name") == stage]
    assert len(entries) == 1, f"{STATUS_FILE} stages key holds {len(entries)} entries named {stage}: {status}"
    return entries[0]


def offset_time(value) -> datetime:
    """The ISO 8601 date-time value; a failed assertion when it is not one or carries no UTC offset."""
    assert isinstance(value, str), f"time value {value!r} is not a string"
    parsed = datetime.fromisoformat(value)
    assert parsed.tzinfo is not None and parsed.utcoffset() is not None, f"time {value!r} carries no UTC offset"
    return parsed
