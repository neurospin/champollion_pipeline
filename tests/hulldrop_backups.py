"""Backup file names of a removed-key file (TASK-HULLDROP-BDRABCZUK-B017A142A143, USER DECISION 2026-12-22 11:55).

A file whose removed key champollion-pipeline or champollion-cortical-tiles takes out is first copied beside itself as
<file name>.<YYYYmmdd-HHMMSS>.bak, the local time of the removal; a name already taken is never overwritten (red's
reading of the user decision: a -<number> before .bak tells the copies of one second apart). Shared by
tests/test_hulldrop_old_config.py (--config files) and tests/test_hulldrop_stale_crop_config.py
(pipeline_loop_2mm.json).
"""

import re
from datetime import datetime, timedelta
from pathlib import Path

STAMP_FORMAT = "%Y%m%d-%H%M%S"
BACKUP_SUFFIX = r"\.([0-9]{8}-[0-9]{6})(-[0-9]+)?\.bak"
# Seconds around the start of a run whose backup names take_backup_names fills in before it.
TAKEN_SECONDS = range(-2, 30)


def backup_stamp(file_path: Path, backup: Path) -> datetime | None:
    """The time stamp of ``backup`` when its name is <name of file_path>.<YYYYmmdd-HHMMSS>[-<number>].bak, else None."""
    match = re.fullmatch(re.escape(file_path.name) + BACKUP_SUFFIX, backup.name)
    return datetime.strptime(match.group(1), STAMP_FORMAT) if match else None


def take_backup_names(file_path: Path) -> dict[Path, bytes]:
    """Write a file under each backup name of ``file_path`` for the seconds around now; return each one's bytes.

    Both the plain name and its -1 form are taken, so a run in those seconds must pick a name still free.
    """
    now = datetime.now()
    taken = {}
    for second in TAKEN_SECONDS:
        stamp = (now + timedelta(seconds=second)).strftime(STAMP_FORMAT)
        for suffix in ("", "-1"):
            path = file_path.with_name(f"{file_path.name}.{stamp}{suffix}.bak")
            content = f"taken before the run: {path.name}\n".encode()
            path.write_bytes(content)
            taken[path] = content
    return taken


def changed_files(taken: dict[Path, bytes]) -> list[Path]:
    """The files of ``taken`` missing now or holding other bytes than they did."""
    return [path for path, content in taken.items() if not path.is_file() or path.read_bytes() != content]
