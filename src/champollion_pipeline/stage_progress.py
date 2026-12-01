"""Stage progress file: <stage output folder>/progress.json, the subject counts a running stage reports.

A stage rewrites the file whole, by renaming a complete temporary file of the same folder onto it, so a reader sees
the previous counts or the new ones, never a partial file. champollion-pipeline reads it while the stage runs and
merges the counts into run_status.json (run_status.py). Standard library only: any stage module may import it.

Inputs:
    A stage's subject counts (write_progress), or the progress.json file of a stage output folder (read_progress).

Outputs:
    <stage output folder>/progress.json: one JSON object {"total": n, "done": n, "failed": n, "skipped": n}, integers
    >= 0, newline-terminated. A write that fails logs one warning naming the file and returns False.

```mermaid
flowchart LR
    stage[stage module] -.write_progress.-> file[(output folder/progress.json)]
    file -.read_progress.-> status[run_status.py ProgressPoll]
```
"""

import json
import logging
import os
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path

logger = logging.getLogger(__name__)

PROGRESS_FILE = "progress.json"
COUNT_KEYS = ("total", "done", "failed", "skipped")


class MalformedProgress(ValueError):
    """The progress file holds no valid subject counts; str(error) is the reason, never the path."""


@dataclass(frozen=True)
class SubjectCounts:
    """The subject counts of one stage: integers >= 0; a bad field raises ValueError naming it."""

    total: int
    done: int
    failed: int
    skipped: int

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int:
                raise ValueError(f"{field.name} is {type(value).__name__} {value!r}, not an integer")
            if value < 0:
                raise ValueError(f"{field.name} is {value}, not >= 0")

    @classmethod
    def parse(cls, raw: object) -> "SubjectCounts":
        """The counts held by a decoded JSON value (extra keys ignored); MalformedProgress when it holds none."""
        if not isinstance(raw, dict):
            raise MalformedProgress(f"{type(raw).__name__} instead of a JSON object")
        missing = [key for key in COUNT_KEYS if key not in raw]
        if missing:
            raise MalformedProgress(f"missing key {', '.join(missing)}")
        try:
            return cls(**{key: raw[key] for key in COUNT_KEYS})
        except ValueError as error:
            raise MalformedProgress(str(error)) from error

    def as_dict(self) -> dict[str, int]:
        """The counts keyed by COUNT_KEYS, in that order."""
        return {key: getattr(self, key) for key in COUNT_KEYS}


def write_progress(folder: str | os.PathLike, *, total: int, done: int, failed: int, skipped: int) -> bool:
    """Replace <folder>/progress.json with the counts by renaming a complete temporary file of folder onto it.

    True when replaced. Bad counts: ValueError, nothing written. OSError (folder missing included; it is never
    created here): one warning naming the file, the temporary file removed, False.
    """
    try:
        # Contract pre: total >= 0, done >= 0, failed >= 0, skipped >= 0 (integers), checked by SubjectCounts.
        counts = SubjectCounts(total=total, done=done, failed=failed, skipped=skipped)
    except ValueError as error:
        raise ValueError(f"StageProgressFile.write_progress pre: {error}") from error
    target = Path(folder) / PROGRESS_FILE
    text = json.dumps(counts.as_dict()) + "\n"
    tmp: str | None = None
    try:
        handle, tmp = tempfile.mkstemp(dir=folder, prefix=f".{PROGRESS_FILE}.", suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
        os.replace(tmp, target)
    except OSError as error:
        logger.warning(f"Stage progress file {target} not written: {error}")
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)
        return False
    return True


def read_progress(folder: str | os.PathLike) -> SubjectCounts | None:
    """The counts in <folder>/progress.json: None when the file is missing, MalformedProgress when it is unreadable
    or holds no valid counts. Logs nothing."""
    target = Path(folder) / PROGRESS_FILE
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as error:
        raise MalformedProgress(f"unreadable: {type(error).__name__}") from error
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as error:
        raise MalformedProgress(f"not JSON: {error.msg} at line {error.lineno} column {error.colno}") from error
    return SubjectCounts.parse(raw)


def remove_progress(folder: str | os.PathLike) -> None:
    """Delete <folder>/progress.json; a missing file is no error, any other OSError propagates."""
    (Path(folder) / PROGRESS_FILE).unlink(missing_ok=True)
