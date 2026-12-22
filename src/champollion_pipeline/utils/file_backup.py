"""Rewrite a file, its former bytes kept beside it (TASK-HULLDROP-BDRABCZUK-B017A142A143).

The backup of ``<file>`` is ``<file>.<YYYYmmdd-HHMMSS>.bak`` in the same folder, the local time of the copy; a name
already taken is never overwritten: ``-<number>`` before ``.bak`` tells the copies of one second apart. Standard
library only (kernel layer).
"""

import os
import stat
import tempfile
from contextlib import suppress
from datetime import datetime

BACKUP_STAMP_FORMAT = "%Y%m%d-%H%M%S"
BACKUP_SUFFIX = ".bak"
_EXCLUSIVE_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL


def compute_backup_name(file_name: str, stamp: str, number: int) -> str:
    """f"{file_name}.{stamp}.bak" when number is 0, else f"{file_name}.{stamp}-{number}.bak"."""
    counter = f"-{number}" if number else ""
    return f"{file_name}.{stamp}{counter}{BACKUP_SUFFIX}"


def _create_free_backup(path: str, stamp: str) -> tuple[int, str]:
    """Open, by exclusive creation, the first backup name of path not taken yet; return its descriptor and path."""
    folder, name = os.path.split(path)
    number = 0
    while True:
        candidate = os.path.join(folder, compute_backup_name(name, stamp, number))
        try:
            return os.open(candidate, _EXCLUSIVE_CREATE, 0o666), candidate
        except FileExistsError:
            number += 1


def write_backup(path: str) -> str:
    """Copy the bytes of path into a new file beside it; return the backup path. Never overwrites an entry.

    An OSError propagates with no backup left behind.
    """
    with open(path, "rb") as source:
        original = source.read()
    stamp = datetime.now().strftime(BACKUP_STAMP_FORMAT)
    descriptor, backup = _create_free_backup(path, stamp)
    try:
        with os.fdopen(descriptor, "wb") as target:
            target.write(original)
    except OSError:
        with suppress(FileNotFoundError):
            os.remove(backup)
        raise
    return backup


def replace_keeping_backup(path: str, content: bytes) -> str:
    """write_backup(path), then path holds content; return the backup path. On OSError path is unchanged.

    The new content goes through a temporary file of the same folder and os.replace, so path never holds part of it;
    path keeps its permission bits. A failed replace leaves neither the temporary file nor the backup behind.
    """
    backup = write_backup(path)
    folder, name = os.path.split(path)
    temporary = None
    try:
        descriptor, temporary = tempfile.mkstemp(dir=folder or os.curdir, prefix=f".{name}.", suffix=".tmp")
        with os.fdopen(descriptor, "wb") as target:
            target.write(content)
        os.chmod(temporary, stat.S_IMODE(os.stat(path).st_mode))
        os.replace(temporary, path)
    except OSError:
        for leftover in (temporary, backup):
            if leftover is not None:
                with suppress(FileNotFoundError):
                    os.remove(leftover)
        raise
    return backup
