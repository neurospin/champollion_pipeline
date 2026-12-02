"""The morphologist-cli Morphologist QC file ``<input>/qc/qc.tsv`` read by the stage 2 input QC.

One reader (``read_morphologist_qc``) and a pure core: which file row matches a scan, by participant_id and the ses-,
acq- and run- entities of the bids cell, the labelled (sul-) rows winning, and whether a matched row marks the scan as
failed. Writes no file; the input_qc.tsv reasons are added by run_cortical_tiles_inputs.apply_morphologist_qc.
"""

import csv
import logging
import os
import re
from collections.abc import Mapping, Sequence
from os.path import join
from typing import NamedTuple

import champollion_utils.logger  # noqa: F401 - installs Logger.trace/output/fail

from champollion_pipeline.utils.qc_report import REASON_SEPARATOR

logger = logging.getLogger(__name__)

MORPHOLOGIST_QC_RELPATH = "qc/qc.tsv"  # <input>/qc/qc.tsv, one file per stage 2 input
MORPHOLOGIST_QC_COLUMNS = ("participant_id", "bids", "morpho_qc")  # named set "Morphologist QC columns": all required
MORPHO_QC_FAILED = "Bad"  # the failing morpho_qc value, compared as written
MATCH_PARTS = ("ses", "acq", "run")  # named set "Morphologist QC match parts" (ana-, sul- ignored)
LABEL_PART = "sul"  # the entity of a labelled row
REASON_MORPHOLOGIST_FAILED = "morphologist_failed"
REASON_INVALID_MORPHOLOGIST_QC = "invalid_morphologist_qc_file"
# An entity <part>-<value> counts at the start of a text or right after "/" or "_"; its value stops at "_", "/" or ".".
_ENTITY_PATTERN = "(?<![^/_]){part}-([^_/.]+)"
_MATCH_PATTERNS = tuple(re.compile(_ENTITY_PATTERN.format(part=part)) for part in MATCH_PARTS)
_LABEL_PATTERN = re.compile(_ENTITY_PATTERN.format(part=LABEL_PART))


class MorphologistQc(NamedTuple):
    """What ``read_morphologist_qc`` found at ``<input>/qc/qc.tsv``."""

    path: str  # absolute path of <input>/qc/qc.tsv
    is_present: bool  # an entry exists at path
    is_valid: bool  # read as UTF-8 text and holds every MORPHOLOGIST_QC_COLUMNS column
    rows: tuple[tuple[str, str, str], ...]  # (participant_id, bids, morpho_qc) per data line, file order


def read_morphologist_qc(input_abs: str) -> MorphologistQc:
    """Read ``<input_abs>/qc/qc.tsv`` in one pass; no entry there gives an absent, invalid file and no record.

    A file that cannot be read as UTF-8 text, or whose header lacks a MORPHOLOGIST_QC_COLUMNS column, gives one ERROR
    record naming its path and ``is_valid`` False. Cells are stripped; a leading byte order mark is dropped.
    """
    path = join(input_abs, MORPHOLOGIST_QC_RELPATH)
    if not os.path.lexists(path):
        return MorphologistQc(path, False, False, ())
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            header = reader.fieldnames or []
            lines = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        logger.error(f"Morphologist QC file {path} unreadable: {error}")
        return MorphologistQc(path, True, False, ())
    missing = [column for column in MORPHOLOGIST_QC_COLUMNS if column not in header]
    if missing:
        logger.error(f"Morphologist QC file {path} lacks the column(s) {', '.join(missing)}")
        return MorphologistQc(path, True, False, ())
    rows = tuple(_read_cells(line) for line in lines)
    return MorphologistQc(path, True, True, rows)


def _read_cells(line: Mapping[str, str | None]) -> tuple[str, str, str]:
    """The stripped participant_id, bids and morpho_qc cells of one data line ("" for a missing cell)."""
    participant, bids, morpho_qc = ((line.get(column) or "").strip() for column in MORPHOLOGIST_QC_COLUMNS)
    return participant, bids, morpho_qc


def compute_match_entities(text: str) -> tuple[str, str, str]:
    """The value of the first ses-, acq- and run- entity of ``text``, in MATCH_PARTS order; "" for an absent one."""
    matches = (pattern.search(text) for pattern in _MATCH_PATTERNS)
    ses, acq, run = (match.group(1) if match else "" for match in matches)
    return ses, acq, run


def is_scan_failed(qc: MorphologistQc, subject: str, scan_text: str) -> bool:
    """True when a kept row matching the scan ``scan_text`` of the subject folder ``subject`` holds morpho_qc Bad.

    A row matches when its participant_id equals ``subject`` and its bids cell has the ses-, acq- and run- entities of
    ``scan_text``. When a matching row is labelled (a sul- entity), the unlabelled matching rows are disregarded.
    False for an invalid file.
    """
    if not qc.is_valid:
        return False
    entities = compute_match_entities(scan_text)
    candidates = [
        (bids, morpho_qc)
        for participant, bids, morpho_qc in qc.rows
        if participant == subject and compute_match_entities(bids) == entities
    ]
    if any(_LABEL_PATTERN.search(bids) for bids, _ in candidates):
        candidates = [(bids, morpho_qc) for bids, morpho_qc in candidates if _LABEL_PATTERN.search(bids)]
    return any(morpho_qc == MORPHO_QC_FAILED for _, morpho_qc in candidates)


def warn_absent_subjects(qc: MorphologistQc, folders: Sequence[str]) -> list[str]:
    """The names of ``folders``, in that order, that no row's participant_id names, one WARNING record each.

    None for an invalid file.
    """
    if not qc.is_valid:
        return []
    named = {participant for participant, _, _ in qc.rows}
    absent = [folder for folder in folders if folder not in named]
    for folder in absent:
        logger.warning(f"subject folder {folder} absent from the Morphologist QC file {qc.path}")
    return absent


def has_morphologist_failure(row: Mapping[str, object]) -> bool:
    """True when the reason cell of ``row`` holds the reason morphologist_failed."""
    return REASON_MORPHOLOGIST_FAILED in str(row["reason"]).split(REASON_SEPARATOR)
