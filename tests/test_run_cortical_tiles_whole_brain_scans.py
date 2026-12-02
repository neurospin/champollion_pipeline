#!/usr/bin/env python3
"""
Stage 2 whole-brain volume per scan in BIDS mode (TASK-ARGDISC-BDRABCZUK-63A5E1D2211D).

A subject folder holding several scans (sub/ses/run/ana, one scan key each) gets, per scan, its own labelling_qc.tsv
row, its own labelling session and its own exclusion decision for the ventricle removal, and its own whole-brain
volume. Synthetic layouts only: classic Morphologist folders below a BIDS subject folder, the cortical_tiles calls
faked (tests.whole_brain_step._RemoveVentricleRecorder writes what the real remove_ventricle leaves on disk).
"""

import csv
from pathlib import Path
from unittest.mock import patch

import pytest

from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.run_cortical_tiles_whole_brain import (
    LABELLING_QC_FILENAME,
    WHOLE_BRAIN_OUT_FILENAME,
    WHOLE_BRAIN_SRC_FILENAME,
    fuse_whole_brain,
    list_side_volumes,
    remove_ventricle_whole_brain,
)
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from tests.stage2_layout import add_graphs, add_labelled_sessions
from tests.whole_brain_step import _RemoveVentricleRecorder

SUBJECT = "sub-01"
DEEPCNN = "deepcnn_session_auto"
DEFAULT = "default_session_auto"
NON_CANDIDATE = "0_auto"  # a labelling session the whole-brain step does not search without --labelling_session
WILDCARD = "t1mri/*/default_analysis/folds/3.1"

# Two scans of SUBJECT differing in one entity: (graph folder below the subject folder, its scan key) per scan.
SCAN_PAIRS = {
    "ses": (
        ("t1mri/ses-1/default_analysis/folds/3.1", "sub-01_ses-1"),
        ("t1mri/ses-2/default_analysis/folds/3.1", "sub-01_ses-2"),
    ),
    "run": (
        ("t1mri/ses-1_run-1/default_analysis/folds/3.1", "sub-01_ses-1_run-1"),
        ("t1mri/ses-1_run-2/default_analysis/folds/3.1", "sub-01_ses-1_run-2"),
    ),
    "ana": (
        ("t1mri/ses-1/ana-1/folds/3.1", "sub-01_ses-1_ana-1"),
        ("t1mri/ses-1/ana-2/folds/3.1", "sub-01_ses-1_ana-2"),
    ),
}
# (--path_to_graph value, entity) cases: graph discovery for every entity; the wildcard matches the
# acquisition folder only, so it reaches the ses and run pairs, not the ana pair.
CASES = [
    pytest.param(None, "ses", id="discovery-ses"),
    pytest.param(None, "run", id="discovery-run"),
    pytest.param(None, "ana", id="discovery-ana"),
    pytest.param(WILDCARD, "ses", id="wildcard-ses"),
    pytest.param(WILDCARD, "run", id="wildcard-run"),
]


def _skeleton_dir(output_dir: Path) -> Path:
    """Where the crop step writes the L/R resampled skeletons and the fusion writes F/."""
    return output_dir.resolve() / DERIVATIVES_FOLDER / "skeletons" / "2mm"


def _whole_brain_dir(output_dir: Path) -> Path:
    return output_dir.resolve() / DERIVATIVES_FOLDER / "whole_brain"


def _lay_scans(root: Path, entity: str, sessions: tuple[list[str], list[str]], sides: str = "LRF") -> tuple[Path, Path]:
    """Lay SUBJECT with the two scans of SCAN_PAIRS[entity] under <root>/input, and their skeletons under <root>/output.

    Each scan folder holds a graph per hemisphere; ``sessions[i]`` lists the labelling sessions holding a labelled
    graph of each hemisphere for scan i. Each scan gets an <side>resampled_skeleton_<scan key> volume per side of
    ``sides``. Returns (input_dir, output_dir).
    """
    input_dir, output_dir = root / "input", root / "output"
    output_dir.mkdir(parents=True)
    for (graph_dir, key), labelled in zip(SCAN_PAIRS[entity], sessions, strict=True):
        add_graphs(input_dir, SUBJECT, graph_dir)
        add_labelled_sessions(input_dir, SUBJECT, graph_dir, labelled)
        for side in sides:
            side_dir = _skeleton_dir(output_dir) / side
            side_dir.mkdir(parents=True, exist_ok=True)
            (side_dir / f"{side}{WHOLE_BRAIN_SRC_FILENAME}_{key}.nii.gz").touch()
    return input_dir, output_dir


def _parsed(input_dir: Path, output_dir: Path, path_to_graph: str | None) -> RunCorticalTiles:
    """A RunCorticalTiles parsed in BIDS mode on the two folders, with --path_to_graph when given."""
    script = RunCorticalTiles()
    extra = ["--path_to_graph", path_to_graph] if path_to_graph else []
    script.parse_args([str(input_dir), str(output_dir), "--path_sk_with_hull", "skeleton/path", "--bids", *extra])
    return script


def _remove_ventricle(root: Path, path_to_graph: str | None, entity: str, sessions) -> _RemoveVentricleRecorder:
    """Lay the two scans, run remove_ventricle_whole_brain on them with a recording fake; return the recorder."""
    input_dir, output_dir = _lay_scans(root, entity, sessions)
    script = _parsed(input_dir, output_dir, path_to_graph)
    recorder = _RemoveVentricleRecorder()
    remove_ventricle_whole_brain(
        script.args, str(_skeleton_dir(output_dir)), str(input_dir.resolve()), str(output_dir.resolve()), recorder
    )
    return recorder


def _labelling_qc_rows(root: Path, path_to_graph: str | None, entity: str, sessions) -> dict[str, dict[str, str]]:
    """Run the whole-brain ventricle removal on the two scans; return labelling_qc.tsv as {participant_id: row}."""
    _remove_ventricle(root, path_to_graph, entity, sessions)
    qc_path = (root / "output").resolve() / DERIVATIVES_FOLDER / LABELLING_QC_FILENAME
    with open(qc_path, newline="") as handle:
        return {row["participant_id"]: row for row in csv.DictReader(handle, delimiter="\t")}


def _keys(entity: str) -> tuple[str, str]:
    return tuple(key for _, key in SCAN_PAIRS[entity])


class TestLabellingQcPerScan:
    """The labelling_qc.tsv row of a scan reads the labelled graphs of that scan only (REQ: labelling QC per scan)."""

    @pytest.mark.parametrize(("path_to_graph", "entity"), CASES)
    def test_unlabelled_scan_fails_beside_a_labelled_sibling(self, tmp_path, path_to_graph, entity):
        first, second = _keys(entity)

        rows = _labelling_qc_rows(tmp_path, path_to_graph, entity, ([DEEPCNN], []))

        assert {key: rows[key]["qc"] for key in (first, second)} == {first: "1", second: "0"}
        assert rows[second]["reason"] == "no_session_dir"

    @pytest.mark.parametrize(("path_to_graph", "entity"), CASES)
    def test_labelled_scan_passes_beside_an_unlabelled_sibling(self, tmp_path, path_to_graph, entity):
        first, second = _keys(entity)

        rows = _labelling_qc_rows(tmp_path, path_to_graph, entity, ([], [DEEPCNN]))

        assert {key: rows[key]["qc"] for key in (first, second)} == {first: "0", second: "1"}

    @pytest.mark.parametrize(("path_to_graph", "entity"), CASES)
    def test_scan_labelled_under_a_searched_session_passes_beside_a_non_candidate_sibling(
        self, tmp_path, path_to_graph, entity
    ):
        """The sibling's graphs sort first and carry only a session the step does not search."""
        _, second = _keys(entity)

        rows = _labelling_qc_rows(tmp_path, path_to_graph, entity, ([NON_CANDIDATE], [DEEPCNN]))

        assert (rows[second]["qc"], rows[second]["reason"]) == ("1", "")


class TestLabellingSessionPerScan:
    """Without --labelling_session, each scan's fused volume goes to remove_ventricle with the first candidate
    session holding a labelled graph of that scan (REQ: labelling session per scan)."""

    @pytest.mark.parametrize(("path_to_graph", "entity"), CASES)
    def test_each_scan_gets_its_own_labelling_session(self, tmp_path, path_to_graph, entity):
        first, second = _keys(entity)

        recorder = _remove_ventricle(tmp_path, path_to_graph, entity, ([DEEPCNN], [DEFAULT]))

        assert recorder.sessions_by_subject == {first: [DEEPCNN], second: [DEFAULT]}


class TestExclusionPerScan:
    """A scan with no labelled graph of its own is left out of ventricle removal, whatever its sibling scans hold
    (REQ: exclusion per scan)."""

    @pytest.mark.parametrize(("path_to_graph", "entity"), CASES)
    def test_unlabelled_scan_is_left_out_beside_a_labelled_sibling(self, tmp_path, path_to_graph, entity):
        first, _ = _keys(entity)

        recorder = _remove_ventricle(tmp_path, path_to_graph, entity, ([DEEPCNN], []))

        assert set(recorder.sessions_by_subject) == {first}

    @pytest.mark.parametrize(("path_to_graph", "entity"), CASES)
    def test_labelled_scan_is_processed_beside_an_unlabelled_sibling(self, tmp_path, path_to_graph, entity):
        _, second = _keys(entity)

        recorder = _remove_ventricle(tmp_path, path_to_graph, entity, ([], [DEEPCNN]))

        assert set(recorder.sessions_by_subject) == {second}


class TestWholeBrainVolumePerScan:
    """run() in BIDS mode writes one whole_brain/F volume per scan passing the labelling pre-check, named by its scan
    key (REQ: one whole-brain volume per scan)."""

    def _run(self, root: Path, path_to_graph: str | None, entity: str, sessions=([DEEPCNN], [DEEPCNN])) -> set[str]:
        """run() on the two scans laid with ``sessions``; return the scan keys of the whole_brain/F volumes."""
        input_dir, output_dir = _lay_scans(root, entity, sessions)
        script = _parsed(input_dir, output_dir, path_to_graph)
        with (
            patch.object(script, "validate_paths", return_value=True),
            patch.object(script, "execute_command", return_value=0),
            patch.object(script, "_generate_mask_npys"),
            patch("champollion_pipeline.run_cortical_tiles.add_left_and_right_volumes.add_left_and_right_volumes"),
            patch(
                "champollion_pipeline.run_cortical_tiles.remove_ventricle.remove_ventricle",
                side_effect=_RemoveVentricleRecorder(),
            ),
        ):
            script.run()
        return set(list_side_volumes(str(_whole_brain_dir(output_dir)), WHOLE_BRAIN_OUT_FILENAME))

    @pytest.mark.parametrize(("path_to_graph", "entity"), CASES)
    def test_each_labelled_scan_gets_its_own_whole_brain_volume(self, tmp_path, path_to_graph, entity):
        volumes = self._run(tmp_path, path_to_graph, entity)

        assert volumes == set(_keys(entity))

    @pytest.mark.parametrize(("path_to_graph", "entity"), CASES)
    def test_scan_labelled_under_a_searched_session_gets_its_volume_beside_a_non_candidate_sibling(
        self, tmp_path, path_to_graph, entity
    ):
        """The case of the Task title: today the sibling's graph folder decides, and no scan gets a volume."""
        _, second = _keys(entity)

        volumes = self._run(tmp_path, path_to_graph, entity, ([NON_CANDIDATE], [DEEPCNN]))

        assert volumes == {second}


class TestFusionPerScan:
    """The fusion check names each scan whose L and R skeletons left no fused volume (REQ: fusion check per scan)."""

    @pytest.mark.parametrize("entity", sorted(SCAN_PAIRS))
    def test_scan_left_without_fused_volume_is_named_in_an_error(self, tmp_path, entity, pipeline_caplog):
        first, second = _keys(entity)
        _, output_dir = _lay_scans(tmp_path, entity, ([DEEPCNN], [DEEPCNN]), sides="LR")
        skeleton_dir = _skeleton_dir(output_dir)

        def fuse_first_scan_only(src_dir, **_):
            (Path(src_dir) / "F").mkdir(exist_ok=True)
            (Path(src_dir) / "F" / f"F{WHOLE_BRAIN_SRC_FILENAME}_{first}.nii.gz").touch()

        is_fused = fuse_whole_brain(str(skeleton_dir), fuse_first_scan_only)

        errors = [record.getMessage() for record in pipeline_caplog.records if record.levelname == "ERROR"]
        assert not is_fused
        assert [message for message in errors if second in message] != []
        assert [message for message in errors if first in message] == []
