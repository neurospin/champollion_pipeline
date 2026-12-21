"""Per-scan producer runners of a streaming run: Morphologist graph and cortical_tiles for one scan.

compute_scan_tiles_dir, compute_scan_crops_dir and find_scan_crops_root are the only place the per-scan tiles
layout <cortical_tiles_output>/scans/<scan path_prefix> (= scans/<subject>/t1mri/<acquisition>, Morphologist's own
layout), the crops folder of one mask version and its crops root are computed; the barrier, the dataset config, the
consumer and the cancel cleanup of the runner import them.
"""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Protocol

from cortical_tiles.brainvisa.utils.skip_list import SKIP_LIST_FILENAME, SKIP_SIDES, load_skip_entries

from champollion_pipeline.config import DatasetConfig
from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
from champollion_pipeline.run_cortical_tiles import INPUT_QC_FILENAME, RunCorticalTiles
from champollion_pipeline.run_cortical_tiles_inputs import CROP_STATUS_PARTIAL, REASON_EXCLUDED_BY_SK_QC
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER, NO_SULCAL_RECOGNITION_OPTION
from champollion_pipeline.utils.morphologist_qc import (
    MORPHOLOGIST_QC_RELPATH,
    REASON_MORPHOLOGIST_FAILED,
    has_morphologist_failure,
)
from champollion_pipeline.utils.qc_report import read_qc_tsv

from .settings import StreamingSettings

logger = logging.getLogger(__name__)

SCAN_TILES_DIRNAME = "scans"
PARTIAL_CODE = CROP_STATUS_PARTIAL


class ScanExcludedBySkQc(RuntimeError):
    """cortical_tiles refused a scan only because its subject has qc 0 in the cohort QC file (--sk_qc_path)."""


class ScanFailedByMorphologistQc(RuntimeError):
    """cortical_tiles refused a scan because the Morphologist QC file qc/qc.tsv marks it as failed."""

    reason = REASON_MORPHOLOGIST_FAILED  # the worker copies it into WorkerResult.reason


class Scan(Protocol):
    """What the producer runners read from a scan identity (file_indexer.ScanId satisfies it)."""

    @property
    def path_prefix(self) -> str:
        """The scan's Morphologist folder <subject>/t1mri/<acquisition>, relative to the subjects directory."""
        ...


def make_single_scan_dir(subjects_dir: str, path_prefix: str) -> tempfile.TemporaryDirectory:
    """Return a temporary directory holding a link <path_prefix> to <subjects_dir>/<path_prefix>.

    It holds only that link's parent directories besides.
    """
    tmp = tempfile.TemporaryDirectory(prefix="champollion_scan_")
    link = os.path.join(tmp.name, path_prefix)
    try:
        os.makedirs(os.path.dirname(link), exist_ok=True)
        os.symlink(os.path.abspath(os.path.join(subjects_dir, path_prefix)), link, target_is_directory=True)
    except OSError:
        tmp.cleanup()
        raise
    return tmp


def compute_scan_tiles_dir(cortical_tiles_output: str, scan: Scan) -> str:
    """Return <cortical_tiles_output>/scans/<scan path_prefix>, e.g. <out>/scans/sub-01/t1mri/ses-1_run-1."""
    return os.path.join(cortical_tiles_output, SCAN_TILES_DIRNAME, scan.path_prefix)


def compute_scan_crops_dir(scan_tiles_dir: str, masks_version: str) -> str:
    """Return <scan_tiles_dir>/<derivatives>/crops/<masks_version>: the crops of one mask version of one scan."""
    return os.path.join(scan_tiles_dir, DERIVATIVES_FOLDER, "crops", masks_version)


def find_scan_crops_root(scan_tiles_dir: str, masks_version: str) -> str | None:
    """Return the 2mm crops directory of one scan's tiles directory, or None when it does not exist."""
    crops = os.path.join(compute_scan_crops_dir(scan_tiles_dir, masks_version), "2mm")
    return crops if os.path.isdir(crops) else None


def _cortical_tiles_argv(
    input_dir: str, output_dir: str, settings: StreamingSettings, dataset: DatasetConfig
) -> list[str]:
    """RunCorticalTiles arguments of one scan, in main.py's order, with the per-worker job count.

    path_to_graph and path_sk_with_hull are passed through unchanged. Datasets whose classic scans sit in
    acquisition folders other than the one these paths name (usually t1mri/default_acquisition/...) must set
    them to t1mri/*/...; the single-scan directory exposes only the scan's own acquisition, so * matches it alone.
    """
    argv = [
        input_dir,
        output_dir,
        f"--path-to-graph={dataset.path_to_graph}",
        f"--path-sk-with-hull={dataset.path_sk_with_hull}",
        f"--njobs={settings.njobs_per_worker}",
        f"--masks={dataset.masks_version}",
    ]
    if dataset.skel_seed is not None:
        argv.append(f"--skel-seed={dataset.skel_seed}")
    if dataset.sk_qc_path:
        argv.append(f"--sk-qc-path={dataset.sk_qc_path}")
        argv.append("--sk-qc-input-only")
    argv.extend(f"--graph-label={label}" for label in dataset.graph_label)
    if dataset.bids:
        argv.append("--bids")
    if dataset.regions:
        argv += ["--regions", *dataset.regions]
    return argv


def _report_partial_result(p: str, skip_dir: str, code: int) -> None:
    """Warn the skipped subjects of each side of a partial cortical_tiles run; ValueError on a malformed skip list."""
    malformed: list[str] = []
    reported = False
    for side in SKIP_SIDES:
        path = os.path.join(skip_dir, SKIP_LIST_FILENAME.format(side=side))
        try:
            subjects = sorted({entry.subject for entry in load_skip_entries(skip_dir, side)})
        except ValueError as error:
            malformed.append(f"{path}: {error}")
            continue
        if subjects:
            reported = True
            logger.warning(
                f"cortical_tiles partial result for scan {p}: side {side} skipped subjects: {', '.join(subjects)}"
            )
    if not reported:
        logger.warning(f"cortical_tiles partial result for scan {p}: return code {code}, no skip-list entry")
    if malformed:
        raise ValueError(f"cortical_tiles malformed skip list for scan {p}: {'; '.join(malformed)}")


def _fetch_rejected_records(tiles_dir: str) -> list[dict[str, object]]:
    """The qc 0 records of the scan's input_qc.tsv, in file order; [] when it is absent or unreadable."""
    try:
        records = read_qc_tsv(os.path.join(tiles_dir, DERIVATIVES_FOLDER, INPUT_QC_FILENAME))
    except (OSError, ValueError):
        return []
    return [record for record in records if record["qc"] == 0]


def _is_failed_by_morphologist_qc(tiles_dir: str) -> bool:
    """True when the scan's input_qc.tsv has a qc 0 record and every qc 0 record's reason holds morphologist_failed."""
    records = _fetch_rejected_records(tiles_dir)
    return bool(records) and all(has_morphologist_failure(record) for record in records)


def _link_dataset_morphologist_qc(subjects_dir: str, input_dir: str) -> None:
    """Link <subjects_dir>/qc/qc.tsv, whatever entry stands there, as <input_dir>/qc/qc.tsv; nothing when absent."""
    source = os.path.join(subjects_dir, MORPHOLOGIST_QC_RELPATH)
    if not os.path.lexists(source):
        return
    link = os.path.join(input_dir, MORPHOLOGIST_QC_RELPATH)
    os.makedirs(os.path.dirname(link), exist_ok=True)
    os.symlink(os.path.abspath(source), link)


def _is_excluded_by_sk_qc_only(tiles_dir: str) -> bool:
    """True when the scan's input_qc.tsv has a qc 0 record and every qc 0 record's only reason is excluded_by_sk_qc."""
    records = _fetch_rejected_records(tiles_dir)
    return bool(records) and all(record["reason"] == REASON_EXCLUDED_BY_SK_QC for record in records)


def run_cortical_tiles_for_scan(scan: Scan, settings: StreamingSettings, dataset: DatasetConfig) -> None:
    """Run cortical_tiles on one scan; code 3 is a partial result, any other non-zero code raises RuntimeError.

    The single-scan input carries a link to the dataset's qc/qc.tsv when one exists. A scan excluded only by the cohort
    QC file raises ScanExcludedBySkQc, a scan failed by the Morphologist QC file raises ScanFailedByMorphologistQc:
    RuntimeErrors the worker turns into SKIPPED.
    """
    p = scan.path_prefix
    scan_input = os.path.join(settings.subjects_dir, p)
    if not os.path.isdir(scan_input):
        raise FileNotFoundError(f"cortical_tiles input for scan {p} not found: {scan_input}")
    out = compute_scan_tiles_dir(dataset.cortical_tiles_output, scan)
    os.makedirs(out, exist_ok=True)
    with make_single_scan_dir(settings.subjects_dir, p) as input_dir:
        _link_dataset_morphologist_qc(settings.subjects_dir, input_dir)
        logger.trace(f"cortical_tiles: scan {p}")
        script = RunCorticalTiles()
        script.parse_args(_cortical_tiles_argv(input_dir, out, settings, dataset))
        code = script.run()
    if code not in (0, PARTIAL_CODE):
        if _is_excluded_by_sk_qc_only(out):
            raise ScanExcludedBySkQc(f"cortical_tiles scan {p} excluded by the cohort QC file (return code {code})")
        if _is_failed_by_morphologist_qc(out):
            raise ScanFailedByMorphologistQc(
                f"cortical_tiles scan {p} failed by the Morphologist QC file: "
                f"{REASON_MORPHOLOGIST_FAILED} (return code {code})"
            )
        raise RuntimeError(f"cortical_tiles failed for scan {p} with return code {code}")
    crops = find_scan_crops_root(out, dataset.masks_version)
    if crops is None:
        logger.warning(f"cortical_tiles QC: no {dataset.masks_version} 2mm crops for scan {p} under {out}")
    else:
        logger.output(f"cortical_tiles crops for scan {p}: {crops}")
    if code == PARTIAL_CODE:
        _report_partial_result(p, os.path.join(out, DERIVATIVES_FOLDER), code)


def run_morphologist_for_scan(raw_scan: str, settings: StreamingSettings, dataset: DatasetConfig) -> None:  # noqa: V107 - uniform producer runner signature
    """Run Morphologist on one raw scan file; a non-zero return code raises RuntimeError."""
    if not os.path.isfile(raw_scan):
        raise FileNotFoundError(f"Morphologist raw scan not found: {raw_scan}")
    name = os.path.basename(raw_scan)
    with tempfile.TemporaryDirectory(prefix="champollion_raw_") as input_dir:
        os.symlink(os.path.abspath(raw_scan), os.path.join(input_dir, name))
        argv = [input_dir, dataset.datasets_root] + (["--bids"] if dataset.bids else [])
        if not dataset.sulcal_recognition:
            argv.append(NO_SULCAL_RECOGNITION_OPTION)
        logger.trace(f"Morphologist: raw scan {name}")
        script = GenerateMorphologistGraphs()
        script.parse_args(argv)
        code = script.run()
    if code != 0:
        raise RuntimeError(f"Morphologist failed for raw scan {name} with return code {code}")
    logger.output(f"Morphologist done for raw scan {name}")
