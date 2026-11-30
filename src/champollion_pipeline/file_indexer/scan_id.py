"""ScanId: identity of one processable scan in the Morphologist layout (subject, acquisition folder)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Named set "scan key parts", in key order: the one definition of a scan's entity parts (stage 1 imports it).
SCAN_KEY_PARTS: tuple[str, ...] = ("ses", "acq", "run", "ana")
# ana- counts only as an entity: at the path start or right after '/' or '_' (never inside a word: banana-2).
_ENTITY_BOUNDARY: dict[str, str] = {"ana": r"(?<![^/_])"}
_SCAN_KEY_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(_ENTITY_BOUNDARY.get(part, "") + rf"{part}-[^_/]+") for part in SCAN_KEY_PARTS
)


def scan_key(subject: str, path: str, bids: bool) -> str:
    """Pipeline scan key of ``subject`` and ``path``: the owner of the scan-id rule.

    Outside BIDS mode the subject alone. In BIDS mode the subject followed by '_' plus the first match in
    ``path`` of each SCAN_KEY_PARTS entity, in that order, an absent entity skipped. Mirror of cortical_tiles
    skip_list.session_key (dev 1d84766), not an import: the kernel layer imports no cortical_tiles.
    """
    if not bids:
        return subject
    return "_".join([subject, *(match[0] for match in (p.search(path) for p in _SCAN_KEY_PATTERNS) if match)])


@dataclass(frozen=True, order=True)
class ScanId:
    """Identity of a single processable scan, in Morphologist's layout.

    Morphologist writes a scan's graphs under ``<subject>/t1mri/<acquisition>/``. ``subject`` is the
    top-level subject folder name and ``acquisition`` the acquisition folder name, kept verbatim and
    never split (``default_acquisition``, ``ses-V1``, ``ses-1_run-1``). Identity, hash and ordering are
    ``(subject, acquisition)``; ``bids`` (the subjects follow --bids naming) is not part of identity.
    ``str()`` is the sequential pipeline's subject ID: ``scan_key(subject, path_prefix, bids)``, the subject
    alone, or with ``bids`` the subject followed by the SCAN_KEY_PARTS entities found in ``path_prefix``.
    """

    subject: str
    acquisition: str
    bids: bool = field(default=False, compare=False)

    @property
    def path_prefix(self) -> str:
        """Relative folder of the scan: ``<subject>/t1mri/<acquisition>``."""
        return f"{self.subject}/t1mri/{self.acquisition}"

    def __str__(self) -> str:
        return scan_key(self.subject, self.path_prefix, self.bids)
