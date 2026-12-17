"""Stage 6 input QC: per-scan checks of the snapshot inputs, run once before any render.

Sulcal scans, keyed and selected as stage 2 keeps them (scan_rows), are checked for one labelled sulcal graph per
hemisphere (and a white mesh on the first labelled graph, reported but not excluding); embeddings IDs for a finite row
in every selected CSV. Results go to ``input_qc.tsv`` in the snapshots folder through the shared QC
report writer. Region-level gaps (UMAP reference files, crop masks, region
graphs) are reported as single warning lines and never give a row.
"""

import csv
import logging
import math
import os
import os.path as osp
from collections.abc import Sequence

from champollion_pipeline.file_indexer.pipeline_checks import natural_key
from champollion_pipeline.snapshot_types.scan_rows import list_scan_graphs
from champollion_pipeline.snapshot_types.sulcal import (
    HEMISPHERES,
    discover_sulcal_graphs,
    find_white_mesh,
    graph_path,
    list_sulcal_subjects,
)
from champollion_pipeline.snapshot_types.tiles import compute_region_graph_path, find_completed_regions
from champollion_pipeline.snapshot_types.umap import compute_umap_reference_paths
from champollion_pipeline.utils.qc_report import read_qc_tsv, write_qc_tsv

logger = logging.getLogger(__name__)

# Stage statuses of stage 6 (generate_snapshots re-exports them)
FAILED_STATUS = 1
PARTIAL_STATUS = 3

QC_FILENAME = "input_qc.tsv"
MISSING_GRAPH_PREFIX = "missing_sulcal_graph_"
SULCAL_RECOGNITION_OPTION = "--enable-sulcal-recognition"
MISSING_WHITE_MESH_COLUMN = "missing_white_mesh"
REASON_SEPARATOR = ";"
NO_GRAPH_REASON = "no graph found"
EMBEDDING_ID_COLUMN = "ID"
_MASK_SKELETON_FILES = ("Lmask_skeleton.nii.gz", "Rmask_skeleton.nii.gz")


class SnapshotsInputQC:
    """Per-subject accumulator; one row per registered subject, in registration order."""

    def __init__(self) -> None:
        self._reasons: dict[str, list[str]] = {}
        self._missing_white_mesh: dict[str, list[str]] = {}

    def add_subject(self, subject: str) -> None:
        """Register ``subject`` (qc 1 while it has no reason); repeated calls are no-ops."""
        self._reasons.setdefault(subject, [])

    def add_reason(self, subject: str, reason: str) -> None:
        """Register ``subject`` and append ``reason`` unless it is already listed."""
        reasons = self._reasons.setdefault(subject, [])
        if reason not in reasons:
            reasons.append(reason)

    def set_missing_white_mesh(self, subject: str, hemispheres: Sequence[str]) -> None:
        """Register ``subject`` and store the hemispheres whose white mesh is missing."""
        self.add_subject(subject)
        self._missing_white_mesh[subject] = list(hemispheres)

    def excluded(self) -> list[str]:
        """Return the subjects with at least one reason, in registration order."""
        return [subject for subject, reasons in self._reasons.items() if reasons]

    def unlabelled(self) -> list[str]:
        """Return the subjects whose reasons are all missing_sulcal_graph_<hemisphere>, in registration order."""
        return [subject for subject, reasons in self._reasons.items() if _only_missing_graphs(reasons)]

    def write(self, output_dir: str) -> str:
        """Write the QC file into ``output_dir`` (header only when no subject) and return its path."""
        path = osp.join(output_dir, QC_FILENAME)
        extra_columns = (MISSING_WHITE_MESH_COLUMN,) if self._missing_white_mesh else ()
        rows = [
            {
                "participant_id": subject,
                "qc": 0 if reasons else 1,
                "reason": REASON_SEPARATOR.join(reasons),
                MISSING_WHITE_MESH_COLUMN: REASON_SEPARATOR.join(self._missing_white_mesh.get(subject, [])),
            }
            for subject, reasons in self._reasons.items()
        ]
        write_qc_tsv(path, rows, extra_columns)
        return path


def check_sulcal_inputs(report, morphologist_dir, args=None, items=None, scans=None) -> None:
    """Record a missing labelled sulcal graph per hemisphere of each stage 2 scan (qc 0), missing white meshes (column
    only) and graph-less subjects.

    A hemisphere whose stage 2 pool holds only graphs with no labelling_set attribute counts as missing, as in the
    stage 2 labelling QC.

    ``items`` is the discover_graphs result and ``scans`` the list_scan_graphs result when the caller holds them, else
    they are computed now. With no subject and no graph anywhere, one row for ``morphologist_dir`` holds the reason
    ``no graph found``. A subject name that no graph carries as its subject attribute gets the same reason. A subject
    folder holding graphs of which stage 2 keeps no scan gets no row. Rows are registered in natural order of their
    participant_id.
    """
    if items is None:
        items = discover_sulcal_graphs(morphologist_dir)
    names = list_sulcal_subjects(morphologist_dir, getattr(args, "subject", None), items)
    if not names:
        report.add_reason(str(morphologist_dir), NO_GRAPH_REASON)
        return
    if scans is None:
        scans = list_scan_graphs(morphologist_dir, args, items)
    graphed = {item.attributes["subject"] for item in items}
    graphless = [name for name in names if name not in graphed]
    for key in sorted([*scans.by_key, *graphless], key=natural_key):
        if key in scans.by_key:
            _check_scan(report, morphologist_dir, key, scans.by_key[key])
        else:
            report.add_reason(key, NO_GRAPH_REASON)


def _check_scan(report, morphologist_dir, key, by_hemi) -> None:
    """Register scan ``key``: a reason per hemisphere with no labelled graph, the white mesh of its first labelled one.

    A graph is labelled when its labelling_set attribute is not None; the pool order is kept.
    """
    report.add_subject(key)
    missing_mesh = []
    for hemi in HEMISPHERES:
        labelled = [item for item in by_hemi[hemi] if item.attributes["labelling_set"] is not None]
        if not labelled:
            report.add_reason(key, f"missing_sulcal_graph_{hemi}")
        elif find_white_mesh(graph_path(morphologist_dir, labelled[0]), labelled[0].attributes) is None:
            missing_mesh.append(hemi)
    if missing_mesh:
        report.set_missing_white_mesh(key, missing_mesh)


def _is_finite(value) -> bool:
    """True when ``value`` is a cell text that parses to a finite float."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _read_embedding_rows(csv_path) -> dict[str, bool] | None:
    """Return ``{ID: every value of its rows is finite}``, or None when the CSV has no ID column."""
    with open(csv_path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if EMBEDDING_ID_COLUMN not in (reader.fieldnames or []):
            return None
        finite: dict[str, bool] = {}
        for row in reader:
            subject = row[EMBEDDING_ID_COLUMN]
            row_finite = all(_is_finite(value) for key, value in row.items() if key != EMBEDDING_ID_COLUMN)
            finite[subject] = finite.get(subject, True) and row_finite
    return finite


def has_kept_subject(csv_path, excluded) -> bool:
    """True when the embeddings CSV holds an ID outside ``excluded``, that is a subject with qc 1 in input_qc.tsv."""
    try:
        rows = _read_embedding_rows(csv_path)
    except (OSError, UnicodeDecodeError, csv.Error):
        return False
    return rows is not None and any(subject not in excluded for subject in rows)


def check_embedding_inputs(report, csvs: Sequence[tuple[str, str, str]]) -> None:
    """Record, per ID of the selected CSVs, a missing or non-finite embeddings row (qc 0)."""
    usable = []
    for csv_path, region, hemi in csvs:
        try:
            rows = _read_embedding_rows(csv_path)
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            log_warning(f"snapshots input QC could not use {csv_path}", [f"{type(exc).__name__}: {exc}"])
            continue
        if rows is None:
            log_warning(f"snapshots input QC could not use {csv_path}", [f"no {EMBEDDING_ID_COLUMN} column"])
            continue
        usable.append((rows, region, hemi))

    subjects = list(dict.fromkeys(subject for rows, _, _ in usable for subject in rows))
    for subject in subjects:
        report.add_subject(subject)
        for rows, region, hemi in usable:
            if subject not in rows:
                report.add_reason(subject, f"missing_embedding_{region}_{hemi}")
            elif not rows[subject]:
                report.add_reason(subject, f"nonfinite_embedding_{region}_{hemi}")


def find_missing_umap_references(reference_data_dir, csvs) -> list[str]:
    """Return the basenames of the missing UMAP model and coordinates files, in CSV order."""
    missing = []
    for _, region, hemi in csvs:
        for path in compute_umap_reference_paths(reference_data_dir, region, hemi):
            if not osp.exists(path):
                missing.append(osp.basename(path))
    return missing


def find_crop_regions_without_mask(crops_dir) -> list[str]:
    """Return the region folders of ``crops_dir`` whose ``mask/`` holds no mask skeleton file."""
    return [
        name
        for name in sorted(os.listdir(crops_dir))
        if osp.isdir(osp.join(crops_dir, name))
        and not any(osp.exists(osp.join(crops_dir, name, "mask", f)) for f in _MASK_SKELETON_FILES)
    ]


def find_missing_region_graphs(champollion_data_root, crops_dir, level) -> list[str]:
    """Return the missing region graph paths of the hemispheres with at least one completed region."""
    completed = find_completed_regions(crops_dir)
    missing = []
    for hemi, side in (("left", "L"), ("right", "R")):
        if not completed[hemi]:
            continue
        path = compute_region_graph_path(champollion_data_root, side, level)
        if not osp.exists(path):
            missing.append(path)
    return missing


def log_warning(label: str, names: Sequence[str]) -> None:
    """Emit one WARNING record ``<label>: <names>``; nothing when ``names`` is empty."""
    if names:
        logger.warning(f"{label}: {', '.join(names)}")


def _only_missing_graphs(reasons: Sequence[str]) -> bool:
    """True when ``reasons`` is not empty and each of them is a missing_sulcal_graph_<hemisphere> reason."""
    return bool(reasons) and all(reason.startswith(MISSING_GRAPH_PREFIX) for reason in reasons)


def report_exclusions(qc_path: str, rows_expected: bool) -> int:
    """Log the qc 0 rows of ``qc_path`` and return the input status: FAILED_STATUS, PARTIAL_STATUS or 0.

    A row whose reasons are all missing_sulcal_graph_<hemisphere> only skips that scan's sulcal snapshots (labels are
    optional): one WARNING names those scans and points to --enable-sulcal-recognition; they give no ERROR, count as
    usable and leave the status at 0. Every other qc 0 row gives one ERROR and PARTIAL_STATUS. FAILED_STATUS, with one
    FAIL, when no row is usable (a zero-row file only if rows_expected).
    """
    records = read_qc_tsv(qc_path)
    skipped = [
        r["participant_id"]
        for r in records
        if r["qc"] == 0 and _only_missing_graphs(r["reason"].split(REASON_SEPARATOR))
    ]
    log_warning(
        "sulcal snapshots skipped for scan(s) with no labelled sulcal graph; to get labelled graphs run stage 1 "
        f"with {SULCAL_RECOGNITION_OPTION} (champollion-morphologist)",
        skipped,
    )
    excluded = [r for r in records if r["qc"] == 0 and r["participant_id"] not in skipped]
    for record in excluded:
        logger.error(f"snapshots input QC excluded {record['participant_id']}: {record['reason']}")
    if (records or rows_expected) and len(excluded) == len(records):
        logger.fail(f"no subject passed the snapshots input QC, see {qc_path}")
        return FAILED_STATUS
    return PARTIAL_STATUS if excluded else 0
