#!/usr/bin/env python3
"""
Generate visualization snapshots for the Champollion pipeline.

Creates three types of visualizations:
1. Sulcal graph mesh from Morphologist output
2. Cortical tiles regions on ICBM152 template (one snapshot per hemisphere)
3. UMAP scatter plot — new subject projected onto UKB40 reference

Requires the BrainVISA/Anatomist environment (runs in headless mode).
"""

import json
import logging
import os
import os.path as osp
import sys
from datetime import datetime

from champollion_utils.script_builder import ScriptBuilder

from champollion_pipeline.derivatives_layout import compute_run_log_path
from champollion_pipeline.process_setup import init_pipeline_process
from champollion_pipeline.snapshot_types.input_qc import (
    SnapshotsInputQC,
    check_embedding_inputs,
    check_sulcal_inputs,
    find_crop_regions_without_mask,
    find_missing_region_graphs,
    find_missing_umap_references,
    has_kept_subject,
    log_warning,
)
from champollion_pipeline.snapshot_types.output_qc import (
    OUTPUT_QC_FILENAME,
    SnapshotFileProgress,
    SnapshotsOutputQC,
)
from champollion_pipeline.snapshot_types.scan_rows import add_scan_selection_options, list_scan_graphs
from champollion_pipeline.snapshot_types.sulcal import (
    discover_sulcal_graphs,
    find_sulcal_graphs,
    find_white_mesh,
    generate_sulcal_graph_snapshot,
    graph_path,
    list_acquisitions,
    plan_sulcal_snapshots,
)
from champollion_pipeline.snapshot_types.tiles import (
    ICBM_MESH_DIR_FALLBACK,
    REGION_GRAPH_ROOT_HINT,
    compute_tiles_snapshot_path,
    find_completed_regions,
    generate_tiles_snapshot,
)
from champollion_pipeline.snapshot_types.umap import (
    compute_umap_snapshot_path,
    discover_umap_pairs,
    generate_umap_snapshot,
    list_embedding_csvs,
    resolve_umap_embeddings_dir,
)
from champollion_pipeline.utils.graph_item import LooseGraphError
from champollion_pipeline.utils.input_kind import AmbiguousSubjectsFolders, resolve_subjects_dir
from champollion_pipeline.utils.lib import LABELLING_SESSION_CANDIDATES, ExplicitLabellingSession
from champollion_pipeline.utils.qc_report import read_qc_tsv, write_run_qc_tsv

logger = logging.getLogger(__name__)

__all__ = [
    "ICBM_MESH_DIR_FALLBACK",
    "REGION_GRAPH_ROOT_HINT",
    "GenerateSnapshots",
    "discover_umap_pairs",
    "find_completed_regions",
    "find_sulcal_graphs",
    "find_white_mesh",
    "generate_sulcal_graph_snapshot",
    "generate_tiles_snapshot",
    "generate_umap_snapshot",
    "list_acquisitions",
    "main",
]

# Camera orientation (x, y, z, w) of each hemisphere's sulcal graph snapshot
SULCAL_VIEW_QUATERNIONS = {"left": (0.5, 0.5, 0.5, 0.5), "right": (0.5, -0.5, -0.5, 0.5)}

FAILED_STATUS = 1
# The input-error status of the command line (a loose graph outside any subject folder)
INPUT_ERROR_STATUS = 2
# Partial success, the status stage 2 gives a partial run
PARTIAL_STATUS = 3


def _report_exclusions(qc_path: str, rows_expected: bool) -> int:
    """Log one ERROR per qc 0 row and one FAIL when no row has qc 1 (a zero-row file only if rows_expected).

    Return FAILED_STATUS on that FAIL, PARTIAL_STATUS with qc 0 and qc 1 rows, else 0.
    """
    records = read_qc_tsv(qc_path)
    for record in records:
        if record["qc"] == 0:
            logger.error(f"snapshots input QC excluded {record['participant_id']}: {record['reason']}")
    if (records or rows_expected) and not any(record["qc"] == 1 for record in records):
        logger.fail(f"no subject passed the snapshots input QC, see {qc_path}")
        return FAILED_STATUS
    return PARTIAL_STATUS if any(record["qc"] == 0 for record in records) else 0


def _report_output_qc(report: SnapshotsOutputQC, output_dir: str) -> int:
    """Write output_qc.tsv, log one ERROR per qc 0 row and one FAIL when no file is usable; return the status."""
    rows = report.compute_rows()
    qc_path = osp.join(output_dir, OUTPUT_QC_FILENAME)
    write_run_qc_tsv(qc_path, rows)
    lost = [row for row in rows if row["qc"] == 0]
    for row in lost:
        logger.error(f"snapshots output QC lost {row['check']}: {row['reason']}")
    if rows and len(lost) == len(rows):
        logger.fail(f"no expected snapshot is usable, see {qc_path}")
        return FAILED_STATUS
    return PARTIAL_STATUS if lost else 0


def _compute_stage_status(input_status: int, output_status: int) -> int:
    """Return the stage status: failed wins over partial, partial over 0."""
    return FAILED_STATUS if FAILED_STATUS in (input_status, output_status) else max(input_status, output_status)


class GenerateSnapshots(ScriptBuilder):
    """Script for generating visualization snapshots."""

    def __init__(self):
        super().__init__(
            script_name="generate_snapshots",
            description="Generate visualization snapshots for Champollion pipeline output",
        )
        (
            self.add_optional_argument("--morphologist_dir", "Path to Morphologist output directory")
            .add_optional_argument(
                "--subject",
                "Subject folder name to narrow the scans to (e.g. sub_0001). "
                "When omitted, every subject is considered.",
            )
            .add_optional_argument(
                "--acquisition",
                "Acquisition folder name to narrow the scans to (e.g. wk30, wk40). "
                "When omitted, the first scan, in natural order of "
                "the scan keys, whose input QC row has qc 1 is rendered.",
            )
            .add_argument(
                "--labelling_session",
                action=ExplicitLabellingSession,
                default=None,
                help=(
                    "Labelling session folder whose sulcal graph is rendered (e.g. deepcnn_session_auto). "
                    "When omitted, each hemisphere uses the first of "
                    f"{', '.join(LABELLING_SESSION_CANDIDATES)} that holds one of its graphs. "
                    "A hemisphere with no graph in that folder keeps all its graphs."
                ),
            )
            .add_optional_argument("--embeddings_dir", "Path to embeddings output directory")
            .add_optional_argument(
                "--model",
                "Model id whose combined embeddings folder <embeddings_dir>/<id> the UMAP step renders. "
                "Without it a flat folder or the only model id folder is used; several model id folders are refused.",
            )
            .add_optional_argument("--cortical_tiles_dir", "Path to cortical tiles crops directory")
            .add_argument("--output_dir", type=str, required=True, help="Directory to save snapshot images")
            .add_optional_argument("--width", "Snapshot width", default=800, type_=int)
            .add_optional_argument("--height", "Snapshot height", default=600, type_=int)
            .add_flag("--sulcal-only", "Only generate sulcal graph snapshots")
            .add_flag("--tiles-only", "Only generate cortical tiles snapshots")
            .add_flag("--umap-only", "Only generate UMAP scatter plots")
            .add_optional_argument("--reference_data_dir", "Path to pre-trained UMAP models and reference coords")
            .add_optional_argument(
                "--umap_region",
                "Comma-separated list of region names to generate UMAP plots for "
                "(e.g. FColl-SRh,S.Or.). Defaults to all regions with available models.",
            )
            .add_optional_argument("--tiles_level", "Region threshold level (0-3)", default=1, type_=int)
            .add_optional_argument("--champollion_data_root", "Override path to Champollion data directory")
        )
        add_scan_selection_options(self)
        self._output_qc = SnapshotsOutputQC()
        self._sulcal_items = None
        self._scans = None
        self._sulcal_shots = None
        self._umap_pairs = None
        self._progress = SnapshotFileProgress()

    def default_log_path(self) -> str:
        """Run-log path of a bare --log: <output_dir>/.log/snapshots_<stamp>.log."""
        return compute_run_log_path(self.args.output_dir, "snapshots", datetime.now().astimezone())

    def run(self) -> int:
        """Run the input QC, the requested snapshot steps and the output QC; return the stage status."""
        os.makedirs(self.args.output_dir, exist_ok=True)

        run_sulcal, run_tiles, run_umap = self._selected_steps()
        if run_umap and not self._choose_umap_embeddings_dir():
            return FAILED_STATUS
        if run_sulcal:
            stop_status = self._stop_on_sulcal_input()
            if stop_status is not None:
                return stop_status
        excluded, input_status = self._run_input_qc(run_sulcal, run_tiles, run_umap)
        self._start_progress(run_sulcal, run_tiles, run_umap, excluded)

        size = (self.args.width, self.args.height)
        all_snapshots = []

        if run_sulcal:
            all_snapshots.extend(self._run_sulcal(size, excluded=excluded))

        if run_tiles:
            all_snapshots.extend(self._run_tiles(size))

        if run_umap:
            all_snapshots.extend(self._run_umap(size, excluded=excluded))

        self._progress.finish()
        logger.output(f"Generated {len(all_snapshots)} snapshot(s)")

        manifest_path = osp.join(self.args.output_dir, "snapshots_manifest.json")
        with open(manifest_path, "w") as f:
            json.dump({"snapshots": all_snapshots}, f, indent=2)
        logger.output(f"Manifest saved to: {manifest_path}")

        output_status = _report_output_qc(self._output_qc, self.args.output_dir)
        return _compute_stage_status(input_status, output_status)

    def _stop_on_sulcal_input(self) -> int | None:
        """Discover the sulcal graphs once; return the stage status when the input stops the stage, else None.

        A graph loose in a folder not named sub- or an invalid selection option (ValueError) gives INPUT_ERROR_STATUS,
        several subjects folders FAILED_STATUS (no --subject only). The stage 2 scans are listed once. Each stop logs
        one ERROR and writes input_qc.tsv with one qc 0 row; no step runs, no manifest is written.
        """
        morphologist_dir = self._morphologist_dir()
        if morphologist_dir is None or not osp.isdir(morphologist_dir):
            return None
        try:
            self._sulcal_items = discover_sulcal_graphs(morphologist_dir)
            if not getattr(self.args, "subject", None):
                resolve_subjects_dir(morphologist_dir)
            self._scans = list_scan_graphs(morphologist_dir, self.args, self._sulcal_items)
        except LooseGraphError as error:
            return self._stop_with_input_error(morphologist_dir, error, INPUT_ERROR_STATUS)
        except AmbiguousSubjectsFolders as error:
            return self._stop_with_input_error(morphologist_dir, error, FAILED_STATUS)
        except ValueError as error:
            return self._stop_with_input_error(morphologist_dir, error, INPUT_ERROR_STATUS)
        return None

    def _stop_with_input_error(self, morphologist_dir, error, status) -> int:
        """Log ``error``, write input_qc.tsv with one qc 0 row for ``morphologist_dir`` naming it, return ``status``."""
        logger.error(str(error))
        report = SnapshotsInputQC()
        report.add_reason(morphologist_dir, " ".join(str(error).split()))
        report.write(self.args.output_dir)
        return status

    def _selected_steps(self) -> tuple[bool, bool, bool]:
        """Return (run_sulcal, run_tiles, run_umap) from the --*-only flags (none set runs all)."""
        only_flags = (self.args.sulcal_only, self.args.tiles_only, self.args.umap_only)
        run_all = not any(only_flags)
        return run_all or self.args.sulcal_only, run_all or self.args.tiles_only, run_all or self.args.umap_only

    def _morphologist_dir(self) -> str | None:
        """Return --morphologist_dir when given and existing, else None."""
        morphologist_dir = self.args.morphologist_dir
        return morphologist_dir if morphologist_dir and osp.exists(morphologist_dir) else None

    def _choose_umap_embeddings_dir(self) -> bool:
        """Point --embeddings_dir at the chosen model id folder; log the refusal and return False when none can be."""
        embeddings_dir = self.args.embeddings_dir
        if not (embeddings_dir and osp.isdir(embeddings_dir)):
            return True
        chosen, refusal = resolve_umap_embeddings_dir(embeddings_dir, self.args.model)
        if refusal:
            logger.error(f"UMAP snapshots refused: {refusal}")
            return False
        self.args.embeddings_dir = chosen
        return True

    def _umap_dirs(self) -> tuple[str, str] | None:
        """Return (embeddings_dir, reference_data_dir) when both are given and exist, else None."""
        dirs = (self.args.embeddings_dir, self.args.reference_data_dir)
        return dirs if all(d and osp.exists(d) for d in dirs) else None

    def _umap_regions(self) -> list[str] | None:
        """Return the --umap_region names, or None when no filter is given."""
        umap_region = getattr(self.args, "umap_region", None)
        return [r.strip() for r in umap_region.split(",")] if umap_region else None

    def _crops_dir(self) -> str | None:
        """Return the crops directory (<dir>/crops/2mm when present) of an existing --cortical_tiles_dir."""
        tiles_dir = self.args.cortical_tiles_dir
        if not tiles_dir or not osp.exists(tiles_dir):
            return None
        candidate = osp.join(tiles_dir, "crops", "2mm")
        return candidate if osp.isdir(candidate) else tiles_dir

    def _run_input_qc(self, run_sulcal, run_tiles, run_umap) -> tuple[frozenset[str], int]:
        """Check the selected steps' inputs, write the QC file, report it, and return (excluded subjects, status)."""
        report = SnapshotsInputQC()
        morphologist_dir = self._morphologist_dir()
        if run_sulcal and morphologist_dir:
            check_sulcal_inputs(report, morphologist_dir, self.args, items=self._sulcal_items, scans=self._scans)
        umap_dirs = self._umap_dirs() if run_umap else None
        csvs = list_embedding_csvs(umap_dirs[0], self._umap_regions()) if umap_dirs else []
        check_embedding_inputs(report, csvs)

        qc_path = report.write(self.args.output_dir)
        status = _report_exclusions(qc_path, rows_expected=run_sulcal or run_umap)
        if umap_dirs:
            reference_data_dir = umap_dirs[1]
            log_warning(
                f"missing UMAP reference file(s) in {reference_data_dir}",
                find_missing_umap_references(reference_data_dir, csvs),
            )
        crops_dir = self._crops_dir() if run_tiles else None
        if crops_dir:
            log_warning(
                f"crop region folder(s) of {crops_dir} with no Lmask_skeleton.nii.gz or "
                "Rmask_skeleton.nii.gz under mask/",
                find_crop_regions_without_mask(crops_dir),
            )
            if self.args.champollion_data_root:
                log_warning(
                    "missing region graph file(s)",
                    find_missing_region_graphs(self.args.champollion_data_root, crops_dir, self.args.tiles_level),
                )
        return frozenset(report.excluded()), status

    def _run_sulcal(self, size, excluded=frozenset()):
        """Generate sulcal graph snapshots of the first scan not excluded by the input QC."""
        snapshots = []
        morphologist_dir = self.args.morphologist_dir
        if not morphologist_dir or not osp.exists(morphologist_dir):
            if morphologist_dir:
                logger.warning(f"Morphologist directory not found: {morphologist_dir}")
            return snapshots

        logger.trace("Generating sulcal graph snapshots...")
        for hemi, out, chosen in self._plan_sulcal(excluded):
            first, *left_out = chosen
            for item in left_out:
                logger.info(
                    f"Sulcal graph {graph_path(morphologist_dir, item)} not rendered: only the first {hemi} graph in "
                    "natural path order is rendered for now (a data selector will replace this rule)"
                )
            first_path = graph_path(morphologist_dir, first)
            white_mesh = find_white_mesh(first_path, first.attributes)
            if white_mesh:
                logger.trace(f"White mesh: {white_mesh}")
            try:
                snap = generate_sulcal_graph_snapshot(
                    first_path,
                    out,
                    size,
                    view_quaternion=SULCAL_VIEW_QUATERNIONS[hemi],
                    mesh_path=white_mesh,
                )
                snapshots.append(snap)
                logger.output(f"Sulcal snapshot {out}: subject {first.attributes['subject']}, graph {first_path}")
            except Exception as e:
                logger.exception(f"Error processing {first_path}: {e}")
            self._progress.settle([out])
        return snapshots

    def _plan_sulcal(self, excluded) -> list:
        """Plan the sulcal snapshots of the first kept scan once per run and register their files."""
        if self._sulcal_shots is not None:
            return self._sulcal_shots
        morphologist_dir = self._morphologist_dir()
        if morphologist_dir is None:
            return []
        if self._scans is None:
            self._scans = list_scan_graphs(morphologist_dir, self.args, self._sulcal_items)
        by_hemi = self._scans.find_first_kept(excluded)
        logger.trace(f"Found {sum(len(v) for v in by_hemi.values())} sulcal graph(s)")
        self._sulcal_shots = plan_sulcal_snapshots(morphologist_dir, by_hemi, self.args)
        self._output_qc.expect_each(out for _, out, _ in self._sulcal_shots)
        return self._sulcal_shots

    def _start_progress(self, run_sulcal, run_tiles, run_umap, excluded) -> None:
        """Register every expected snapshot file and count the UMAP plots left out, then write the fixed total."""
        if run_sulcal:
            self._plan_sulcal(excluded)
        crops_dir = self._crops_dir() if run_tiles else None
        if crops_dir:
            self._expect_tiles_files(osp.join(self.args.output_dir, "tiles_masks.png"), crops_dir)
        umap_dirs = self._umap_dirs() if run_umap else None
        skipped_plots = 0
        if umap_dirs:
            self._umap_pairs = discover_umap_pairs(*umap_dirs, regions=self._umap_regions())
            self._expect_umap_files(osp.join(self.args.output_dir, "umap.png"), self._umap_pairs, excluded)
            skipped_plots = len(list_embedding_csvs(umap_dirs[0], self._umap_regions())) - len(self._umap_pairs)
        self._progress.start(self.args.output_dir, self._output_qc.expected_paths(), skipped_plots)

    def _expect_tiles_files(self, out, crops_dir) -> list[str]:
        """Register and return the snapshot file of each hemisphere with a completed crop region."""
        completed = find_completed_regions(crops_dir)
        return self._output_qc.expect_each(
            compute_tiles_snapshot_path(out, hemi) for hemi, regions in completed.items() if regions
        )

    def _expect_umap_files(self, out, pairs, excluded) -> list[str]:
        """Register and return the plot file of each discovered pair whose embeddings CSV holds a kept subject."""
        return self._output_qc.expect_each(
            compute_umap_snapshot_path(out, region, hemi)
            for csv_path, _, _, region, hemi in pairs
            if has_kept_subject(csv_path, excluded)
        )

    def _run_tiles(self, size):
        """Generate cortical tiles snapshots."""
        snapshots = []
        # Accept either the crops/2mm/ path directly or the cortical_tiles root
        crops_dir = self._crops_dir()
        if crops_dir:
            logger.trace("Generating cortical tiles snapshots...")
            out = osp.join(self.args.output_dir, "tiles_masks.png")
            paths = self._expect_tiles_files(out, crops_dir)
            try:
                snaps = generate_tiles_snapshot(
                    crops_dir,
                    out,
                    size,
                    level=self.args.tiles_level,
                    champollion_data_root=self.args.champollion_data_root,
                )
                snapshots.extend(snaps)
            except ImportError as e:
                logger.error(f"Anatomist not available for tiles snapshot: {e}")
            except Exception as e:
                logger.exception(f"Error generating tiles snapshot: {e}")
            self._progress.settle(paths)
        elif self.args.cortical_tiles_dir:
            logger.warning(f"Cortical tiles directory not found: {self.args.cortical_tiles_dir}")
        return snapshots

    def _run_umap(self, size, excluded=frozenset()):
        """Generate UMAP scatter plots."""
        snapshots = []

        if not self.args.embeddings_dir:
            return snapshots
        if not osp.exists(self.args.embeddings_dir):
            logger.warning(f"Embeddings directory not found: {self.args.embeddings_dir}")
            return snapshots
        if not self.args.reference_data_dir:
            logger.warning(
                "UMAP skipped: no --reference_data_dir given; UMAP needs a locally fitted UMAP reference of the same "
                f"Mask version as the embeddings in {self.args.embeddings_dir}"
            )
            return snapshots
        if not osp.exists(self.args.reference_data_dir):
            logger.warning(f"Reference data directory not found: {self.args.reference_data_dir}")
            return snapshots

        regions = self._umap_regions()
        if regions:
            logger.trace(f"UMAP region filter: {', '.join(regions)}")

        logger.trace("Generating UMAP scatter plots...")
        out = osp.join(self.args.output_dir, "umap.png")
        pairs = self._umap_pairs
        if pairs is None:
            pairs = discover_umap_pairs(self.args.embeddings_dir, self.args.reference_data_dir, regions=regions)
        paths = self._expect_umap_files(out, pairs, excluded)
        self._progress.skip_plots()
        try:
            snaps = generate_umap_snapshot(
                self.args.embeddings_dir,
                self.args.reference_data_dir,
                out,
                size,
                regions=regions,
                exclude_ids=excluded,
                pairs=pairs,
                on_plot=lambda path: self._progress.settle([path]),
            )
            snapshots.extend(snaps)
        except Exception as e:
            logger.exception(f"Error generating UMAP snapshot: {e}")
        self._progress.settle(paths)
        return snapshots


def main():
    init_pipeline_process()
    script = GenerateSnapshots()
    return script.main()


if __name__ == "__main__":
    sys.exit(main())
