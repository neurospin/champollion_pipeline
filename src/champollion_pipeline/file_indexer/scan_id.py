"""ScanId and the pipeline scan key: identity of one processable scan in the Morphologist layout."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

# Named set "scan key parts", in key order: the one definition of a scan's entity parts (stage 1 imports it).
SCAN_KEY_PARTS: tuple[str, ...] = ("ses", "acq", "run", "ana")
# Named set "folders that name no acquisition" (mirror of cortical_tiles skip_list.NO_ACQUISITION_FOLDERS at 810010a):
# a classic path whose folder right below the last t1mri folder is one of these keys the subject alone.
NO_ACQUISITION_FOLDERS: frozenset[str] = frozenset(
    {"default_acquisition", "default_analysis", "folds", "registration", "segmentation"}
)
_CLASSIC_ACQUISITION_PARENT = "t1mri"  # local, not pipeline_checks.T1MRI_DIR: pipeline_checks imports this module
# ana- counts only as an entity: at the path start or right after '/' or '_' (never inside a word: banana-2).
_ENTITY_BOUNDARY: dict[str, str] = {"ana": r"(?<![^/_])"}
_SCAN_KEY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(_ENTITY_BOUNDARY.get(part, "") + rf"{part}-[^_/]+") for part in SCAN_KEY_PARTS
)


def _find_classic_acquisition(path: str) -> str | None:
    """Folder right below the last t1mri folder of ``path`` (its last component read as a file name); else None."""
    folders = path.split(os.sep)[:-1]
    if _CLASSIC_ACQUISITION_PARENT not in folders:
        return None
    index = len(folders) - 1 - folders[::-1].index(_CLASSIC_ACQUISITION_PARENT)
    return folders[index + 1] if index + 1 < len(folders) else None


def _classic_key(subject: str, acquisition: str | None) -> str:
    """Classic scan key (stage 2's crop id): ``subject_acquisition``, or the subject alone when ``acquisition`` is
    empty, None or one of NO_ACQUISITION_FOLDERS."""
    if not acquisition or acquisition in NO_ACQUISITION_FOLDERS:
        return subject
    return f"{subject}_{acquisition}"


def scan_key(subject: str, path: str, bids: bool) -> str:
    """Pipeline scan key of ``subject`` and ``path``: the owner of the scan-id rule.

    Outside BIDS mode the subject followed by '_' and the folder right below the last t1mri folder of
    ``path`` (the last component of ``path`` is read as a file name: a folder path ends with a separator);
    the subject alone when that folder is missing or one of NO_ACQUISITION_FOLDERS. In BIDS mode the
    subject followed by '_' plus the first match in ``path`` of each SCAN_KEY_PARTS entity, in that order,
    an absent entity skipped. Mirror of cortical_tiles skip_list.session_key (dev 810010a), not an import:
    the kernel layer imports no cortical_tiles.
    """
    if bids:
        result = "_".join([subject, *(match[0] for match in (p.search(path) for p in _SCAN_KEY_PATTERNS) if match)])
    else:
        result = _classic_key(subject, _find_classic_acquisition(path))
        assert result == subject or result.startswith(subject + "_"), "scan_key post: classic key"
    assert result.startswith(subject), "scan_key post: result starts with the subject"
    return result


@dataclass(frozen=True, order=True)
class ScanId:
    """Identity of a single processable scan, in Morphologist's layout.

    Morphologist writes a scan's graphs under ``<subject>/t1mri/<acquisition>/``. ``subject`` is the
    top-level subject folder name and ``acquisition`` the acquisition folder name, kept verbatim and
    never split (``default_acquisition``, ``ses-V1``, ``ses-1_run-1``). Identity, hash and ordering are
    ``(subject, acquisition)``; ``bids`` (the subjects follow --bids naming) is not part of identity.
    ``str()`` is the streaming pipeline's subject ID: without ``bids`` stage 2's crop id,
    ``_classic_key(subject, acquisition)`` (``subject_acquisition``, the subject alone when the acquisition is
    empty or one of NO_ACQUISITION_FOLDERS); with ``bids``
    ``scan_key(subject, path_prefix, True)``, the subject followed by the SCAN_KEY_PARTS entities found in
    ``path_prefix``.
    """

    subject: str
    acquisition: str
    bids: bool = field(default=False, compare=False)

    @property
    def path_prefix(self) -> str:
        """Relative folder of the scan: ``<subject>/t1mri/<acquisition>``."""
        return f"{self.subject}/t1mri/{self.acquisition}"

    def __str__(self) -> str:
        if not self.bids:
            return _classic_key(self.subject, self.acquisition)
        return scan_key(self.subject, self.path_prefix, True)
