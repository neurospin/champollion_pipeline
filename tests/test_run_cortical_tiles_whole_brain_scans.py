#!/usr/bin/env python3
"""
Stage 2 whole-brain volume per scan in BIDS mode (TASK-ARGDISC-BDRABCZUK-63A5E1D2211D).

A subject folder holding several scans (sub/ses/run/ana, one scan key each) gets, per scan, its own labelling_qc.tsv
row, its own labelling session and its own exclusion decision for the ventricle removal, and its own whole-brain
volume. Synthetic layouts only: classic Morphologist folders below a BIDS subject folder, the cortical_tiles calls
faked (tests.whole_brain_step._RemoveVentricleRecorder writes what the real remove_ventricle leaves on disk).

Outside BIDS mode (TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F, user decision 2026-12-03 11:05, design Q3): once the
cortical_tiles gitlink is bumped to the classic acquisition key, the fused volume of a classic scan held in a t1mri
acquisition folder is named <subject folder>_<acquisition folder> (aa02_3TV0). The whole-brain step reads that id as in
BIDS mode: its subject folder, then the graphs whose scan key is the id. TestClassicAcquisitionScans covers
REQ-ARGDISC-BDRABCZUK-F39BB4861988 (labelling_qc.tsv row), -5C85CA467CB2 (labelling session), -56F48EC15440 (left out)
and -55E3E953B765 (one whole-brain volume per scan). The scan key spelling is cortical_tiles' own: the expected keys
are skip_list.session_key of the checkout, never restated here.
"""

import csv
from pathlib import Path
from unittest.mock import patch

import pytest
from cortical_tiles.brainvisa.utils.skip_list import session_key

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
DISCOVERY_CASES = [
    pytest.param(None, "ses", id="discovery-ses"),
    pytest.param(None, "run", id="discovery-run"),
    pytest.param(None, "ana", id="discovery-ana"),
]
WILDCARD_CASES = [
    pytest.param(WILDCARD, "ses", id="wildcard-ses"),
    pytest.param(WILDCARD, "run", id="wildcard-run"),
]
CASES = DISCOVERY_CASES + WILDCARD_CASES
# Outside BIDS mode: CLASSIC_SUBJECT holds two SENIOR-like t1mri acquisition folders, one scan each; the wildcard
# matches the acquisition folder.
CLASSIC = "classic"
CLASSIC_SUBJECT = "aa02"
CLASSIC_GRAPH_DIRS = ("t1mri/3TV0/default_analysis/folds/3.1", "t1mri/3TV5/default_analysis/folds/3.1")
CLASSIC_CASES = [pytest.param(None, CLASSIC, id="discovery"), pytest.param(WILDCARD, CLASSIC, id="wildcard")]
NO_LABELLED_SUBJECT = "no subject passed the labelling pre-check"  # the WARNING of a whole-brain volume left out


def _skeleton_dir(output_dir: Path) -> Path:
    """Where the crop step writes the L/R resampled skeletons and the fusion writes F/."""
    return output_dir.resolve() / DERIVATIVES_FOLDER / "skeletons" / "2mm"


def _whole_brain_dir(output_dir: Path) -> Path:
    return output_dir.resolve() / DERIVATIVES_FOLDER / "whole_brain"


def _classic_pairs() -> tuple[tuple[str, str], ...]:
    """(graph folder, scan key) of each CLASSIC_GRAPH_DIRS scan, the key being cortical_tiles' session key of its graph
    in the checkout."""
    pairs = tuple(
        (graph_dir, session_key(CLASSIC_SUBJECT, f"{CLASSIC_SUBJECT}/{graph_dir}/L{CLASSIC_SUBJECT}.arg", False))
        for graph_dir in CLASSIC_GRAPH_DIRS
    )
    assert pairs[0][1] != CLASSIC_SUBJECT, (
        "the cortical_tiles checkout keys a classic acquisition graph by the subject alone: external/cortical_tiles "
        "is not bumped to the classic acquisition key (cortical_tiles TASK-ARGDISC-BDRABCZUK-603F3B14D076)"
    )
    return pairs


def _pairs(entity: str) -> tuple[tuple[str, str], ...]:
    """(graph folder below the subject folder, scan key) of the scans of ``entity``."""
    return _classic_pairs() if entity == CLASSIC else SCAN_PAIRS[entity]


def _lay_scans(root: Path, entity: str, sessions: tuple[list[str], ...], sides: str = "LRF") -> tuple[Path, Path]:
    """Lay the subject of ``entity`` with the first len(sessions) scans of _pairs(entity) under <root>/input, and their
    skeletons under <root>/output.

    Each scan folder holds a graph per hemisphere; ``sessions[i]`` lists the labelling sessions holding a labelled
    graph of each hemisphere for scan i. Each scan gets an <side>resampled_skeleton_<scan key> volume per side of
    ``sides``. Returns (input_dir, output_dir).
    """
    input_dir, output_dir = root / "input", root / "output"
    output_dir.mkdir(parents=True)
    subject = CLASSIC_SUBJECT if entity == CLASSIC else SUBJECT
    for (graph_dir, key), labelled in zip(_pairs(entity)[: len(sessions)], sessions, strict=True):
        add_graphs(input_dir, subject, graph_dir)
        add_labelled_sessions(input_dir, subject, graph_dir, labelled)
        for side in sides:
            side_dir = _skeleton_dir(output_dir) / side
            side_dir.mkdir(parents=True, exist_ok=True)
            (side_dir / f"{side}{WHOLE_BRAIN_SRC_FILENAME}_{key}.nii.gz").touch()
    return input_dir, output_dir


def _parsed(input_dir: Path, output_dir: Path, path_to_graph: str | None, entity: str) -> RunCorticalTiles:
    """A RunCorticalTiles parsed on the two folders, in BIDS mode unless ``entity`` is CLASSIC, with --path_to_graph
    when given."""
    script = RunCorticalTiles()
    extra = ["--path_to_graph", path_to_graph] if path_to_graph else []
    mode = [] if entity == CLASSIC else ["--bids"]
    script.parse_args([str(input_dir), str(output_dir), "--path_sk_with_hull", "skeleton/path", *mode, *extra])
    return script


def _remove_ventricle(root: Path, path_to_graph: str | None, entity: str, sessions) -> _RemoveVentricleRecorder:
    """Lay the two scans, run remove_ventricle_whole_brain on them with a recording fake; return the recorder."""
    input_dir, output_dir = _lay_scans(root, entity, sessions)
    script = _parsed(input_dir, output_dir, path_to_graph, entity)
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


def _keys(entity: str) -> tuple[str, ...]:
    return tuple(key for _, key in _pairs(entity))


def _whole_brain_volumes(root: Path, path_to_graph: str | None, entity: str, sessions) -> set[str]:
    """run() on the scans laid with ``sessions``; return the scan keys of the whole_brain/F volumes."""
    input_dir, output_dir = _lay_scans(root, entity, sessions)
    script = _parsed(input_dir, output_dir, path_to_graph, entity)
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
        return _whole_brain_volumes(root, path_to_graph, entity, sessions)

    @pytest.mark.parametrize(("path_to_graph", "entity"), CASES)
    def test_each_labelled_scan_gets_its_own_whole_brain_volume(self, tmp_path, path_to_graph, entity):
        volumes = self._run(tmp_path, path_to_graph, entity)

        assert volumes == set(_keys(entity))

    @pytest.mark.parametrize(("path_to_graph", "entity"), WILDCARD_CASES)
    def test_scan_labelled_under_a_searched_session_gets_its_volume_beside_a_non_candidate_sibling(
        self, tmp_path, path_to_graph, entity
    ):
        """The case of the Task title: today the sibling's graph folder decides, and no scan gets a volume. With
        --path_to_graph the default session folders alone are searched (REQ-ARGDISC-BDRABCZUK-0E37D497381A)."""
        _, second = _keys(entity)

        volumes = self._run(tmp_path, path_to_graph, entity, ([NON_CANDIDATE], [DEEPCNN]))

        assert volumes == {second}

    @pytest.mark.parametrize(("path_to_graph", "entity"), DISCOVERY_CASES)
    def test_scan_labelled_under_a_non_candidate_session_gets_its_volume_without_path_to_graph(
        self, tmp_path, path_to_graph, entity
    ):
        """User decision 2026-12-04 17:09 (TASK-SCANKEY-BDRABCZUK-35679D395CED, design Q2): without --path_to_graph
        the 0_auto scan's kept auto set is read wherever it is held, so both scans get their volume."""
        volumes = self._run(tmp_path, path_to_graph, entity, ([NON_CANDIDATE], [DEEPCNN]))

        assert volumes == set(_keys(entity))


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


class TestClassicAcquisitionScans:
    """Outside BIDS mode, the fused volume of a scan held in a t1mri acquisition folder, named by its scan key, gets its
    labelling_qc.tsv row, its labelling session, its exclusion decision and its whole-brain volume from the graphs of
    that scan, as in BIDS mode (user decision 2026-12-03 11:05)."""

    @pytest.mark.parametrize(("path_to_graph", "entity"), CLASSIC_CASES)
    def test_unlabelled_acquisition_scan_fails_beside_a_labelled_sibling(self, tmp_path, path_to_graph, entity):
        """REQ-ARGDISC-BDRABCZUK-F39BB4861988."""
        first, second = _keys(entity)

        rows = _labelling_qc_rows(tmp_path, path_to_graph, entity, ([DEEPCNN], []))

        assert {key: rows[key]["qc"] for key in (first, second)} == {first: "1", second: "0"}, rows
        assert rows[second]["reason"] == "no_session_dir"

    @pytest.mark.parametrize(("path_to_graph", "entity"), CLASSIC_CASES)
    def test_labelled_acquisition_scan_passes_beside_an_unlabelled_sibling(self, tmp_path, path_to_graph, entity):
        """REQ-ARGDISC-BDRABCZUK-F39BB4861988."""
        first, second = _keys(entity)

        rows = _labelling_qc_rows(tmp_path, path_to_graph, entity, ([], [DEEPCNN]))

        assert {key: rows[key]["qc"] for key in (first, second)} == {first: "0", second: "1"}, rows

    @pytest.mark.parametrize(("path_to_graph", "entity"), CLASSIC_CASES)
    def test_each_acquisition_scan_gets_its_own_labelling_session(self, tmp_path, path_to_graph, entity):
        """REQ-ARGDISC-BDRABCZUK-5C85CA467CB2."""
        first, second = _keys(entity)

        recorder = _remove_ventricle(tmp_path, path_to_graph, entity, ([DEEPCNN], [DEFAULT]))

        assert recorder.sessions_by_subject == {first: [DEEPCNN], second: [DEFAULT]}

    @pytest.mark.parametrize(("path_to_graph", "entity"), CLASSIC_CASES)
    def test_unlabelled_acquisition_scan_is_left_out_beside_a_labelled_sibling(self, tmp_path, path_to_graph, entity):
        """REQ-ARGDISC-BDRABCZUK-56F48EC15440."""
        first, _ = _keys(entity)

        recorder = _remove_ventricle(tmp_path, path_to_graph, entity, ([DEEPCNN], []))

        assert set(recorder.sessions_by_subject) == {first}

    @pytest.mark.parametrize(("path_to_graph", "entity"), CLASSIC_CASES)
    def test_each_labelled_acquisition_scan_gets_its_own_whole_brain_volume(self, tmp_path, path_to_graph, entity):
        """REQ-ARGDISC-BDRABCZUK-55E3E953B765."""
        volumes = _whole_brain_volumes(tmp_path, path_to_graph, entity, ([DEEPCNN], [DEEPCNN]))

        assert volumes == set(_keys(entity))

    @pytest.mark.parametrize(("path_to_graph", "entity"), CLASSIC_CASES)
    def test_single_acquisition_scan_keeps_its_whole_brain_volume(
        self, tmp_path, path_to_graph, entity, pipeline_caplog
    ):
        """REQ-ARGDISC-BDRABCZUK-55E3E953B765: the subject folder holds the 3TV0 acquisition folder alone (the
        SENIOR-like case of the user decision); its volume is written, with no left-out WARNING."""
        first = _keys(entity)[0]

        volumes = _whole_brain_volumes(tmp_path, path_to_graph, entity, ([DEEPCNN],))

        warnings = [record.getMessage() for record in pipeline_caplog.records if record.levelname == "WARNING"]
        assert volumes == {first}, warnings
        assert [message for message in warnings if NO_LABELLED_SUBJECT in message] == []
