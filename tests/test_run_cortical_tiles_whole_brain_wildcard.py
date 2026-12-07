#!/usr/bin/env python3
"""
Unit tests for the whole-brain step of run_cortical_tiles.py: --path_to_graph wildcard resolution and the kept
labelling set (moved out of test_run_cortical_tiles_whole_brain.py; the shared helpers are imported from
whole_brain_step.py).
"""

import csv
from pathlib import Path

from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.run_cortical_tiles_whole_brain import (
    LABELLING_QC_FILENAME,
    WHOLE_BRAIN_SRC_FILENAME,
    remove_ventricle_whole_brain,
)
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture
from tests.whole_brain_step import (
    _ANALYSIS_WILDCARD_PATH_TO_GRAPH,
    _WILDCARD_SESSION,
    _RemoveVentricleRecorder,
    _resolved_graph_path,
    _run_wildcard_step,
    _warnings_mentioning,
    _wildcard_scan_key,
)


class TestPathToGraphWildcardResolution:
    """Non-BIDS --path_to_graph holding ``*`` (as the README advises), resolved per subject.

    cortical_tiles' remove_ventricle joins path_to_graph literally without --bids,
    so run() passes it, per subject, the one folder under ``<input>/<subject>``
    that path_to_graph matches with ``*`` as a wildcard; a subject matching no
    folder, or two or more, is excluded from whole-brain ventricle removal
    (coupling report risk 2).

    Each fused volume is named by its scan key (``_wildcard_scan_key``): once the cortical_tiles gitlink is bumped to
    the classic acquisition key (TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F), a match in a named acquisition folder is its own
    scan, so the ambiguous case is two analysis folders below one acquisition folder.
    """

    def test_wildcard_resolved_to_the_matched_folder(self, temp_dir):
        """REQ-WHOLEBRAIN-BDRABCZUK-8028CE6C4890."""
        recorder, _, _ = _run_wildcard_step(temp_dir, {"subj01": ["default_acquisition"]})

        assert recorder.path_to_graph_by_subject == {
            _wildcard_scan_key("subj01", "default_acquisition"): [_resolved_graph_path("default_acquisition")]
        }

    def test_wildcard_resolved_per_subject(self, temp_dir):
        """REQ-WHOLEBRAIN-BDRABCZUK-8028CE6C4890: subjects matching different folders
        each get their own folder."""
        recorder, _, _ = _run_wildcard_step(temp_dir, {"subj01": ["acq_a"], "subj02": ["acq_b"]})

        first, second = _wildcard_scan_key("subj01", "acq_a"), _wildcard_scan_key("subj02", "acq_b")
        assert recorder.path_to_graph_by_subject == {
            first: [_resolved_graph_path("acq_a")],
            second: [_resolved_graph_path("acq_b")],
        }
        assert recorder.sessions_by_subject == {first: [_WILDCARD_SESSION], second: [_WILDCARD_SESSION]}

    def test_subject_with_no_matching_folder_is_excluded(self, temp_dir):
        """REQ-WHOLEBRAIN-BDRABCZUK-D1E16A7827A2."""
        recorder, _, _ = _run_wildcard_step(temp_dir, {"subj01": ["default_acquisition"], "subj05": []})

        assert recorder.path_to_graph_by_subject == {
            _wildcard_scan_key("subj01", "default_acquisition"): [_resolved_graph_path("default_acquisition")]
        }

    def test_subject_with_several_matching_folders_is_excluded(self, temp_dir):
        """REQ-WHOLEBRAIN-BDRABCZUK-3AE09F03A6E7: an ambiguous match is not guessed (two analysis folders of one
        acquisition folder, one scan)."""
        recorder, _, _ = _run_wildcard_step(
            temp_dir,
            {"subj01": ["default_analysis"], "subj06": ["analysis_a", "analysis_b"]},
            path_to_graph=_ANALYSIS_WILDCARD_PATH_TO_GRAPH,
        )

        kept = _wildcard_scan_key("subj01", "default_analysis", _ANALYSIS_WILDCARD_PATH_TO_GRAPH)
        assert recorder.path_to_graph_by_subject == {
            kept: [_resolved_graph_path("default_analysis", _ANALYSIS_WILDCARD_PATH_TO_GRAPH)]
        }

    def test_unresolved_subjects_are_listed_in_the_one_exclusion_warning(self, temp_dir, pipeline_caplog):
        """REQ-WHOLEBRAIN-BDRABCZUK-D1E16A7827A2 and -3AE09F03A6E7 exclusions go through
        the existing one-line warning (REQ-LABELSESSION-BDRABCZUK-56365C1DEE1F)."""
        _run_wildcard_step(
            temp_dir,
            {"subj01": ["default_analysis"], "subj05": [], "subj06": ["analysis_a", "analysis_b"]},
            path_to_graph=_ANALYSIS_WILDCARD_PATH_TO_GRAPH,
        )

        matching = _warnings_mentioning("sulcal recognition", pipeline_caplog)
        assert len(matching) == 1
        assert "subj05" in matching[0]
        assert "subj06" in matching[0]
        assert "subj01" not in matching[0]


class TestWholeBrainKeptLabel:
    """Without --path_to_graph, the whole-brain labelling_qc.tsv row of a scan reads the labelling set stage 2's graph
    selection keeps under --graph_label (REQ-LABELQC-BDRABCZUK-8D0EA3654105; suspected item of
    TASK-SCANKEY-BDRABCZUK-35679D395CED: the row read the first labelling session candidate instead)."""

    @staticmethod
    def _remove_ventricle(tmp_path: Path) -> tuple[Path, _RemoveVentricleRecorder]:
        """Run the whole-brain removal with --graph_label manual on s1, whose auto set lacks R and whose manual set
        holds both sides; return the output folder and the fake remove_ventricle."""
        input_dir, output_dir = tmp_path / "input", tmp_path / "output"
        graph_dir = input_dir / "s1" / "t1mri" / "default_acquisition" / "default_analysis" / "folds" / "3.1"
        for session, sides in (("default_session_auto", "L"), ("default_session_manual", "LR")):
            (graph_dir / session).mkdir(parents=True)
            for side in sides:
                (graph_dir / session / f"{side}s1_{session}.arg").touch()
        skeleton_dir = output_dir.resolve() / DERIVATIVES_FOLDER / "skeletons" / "2mm"
        for side in "LRF":
            (skeleton_dir / side).mkdir(parents=True)
            (skeleton_dir / side / f"{side}{WHOLE_BRAIN_SRC_FILENAME}_s1.nii.gz").touch()
        script = RunCorticalTiles()
        script.parse_args(
            [str(input_dir), str(output_dir), "--path_sk_with_hull", "skeleton/path", "--graph_label", "manual"]
        )
        recorder = _RemoveVentricleRecorder()
        remove_ventricle_whole_brain(
            script.args,
            str(skeleton_dir),
            str(input_dir.resolve()),
            str(output_dir.resolve()),
            recorder,
        )
        return output_dir, recorder

    def test_row_reads_the_kept_labelling_set(self, tmp_path):
        """REQ-LABELQC-BDRABCZUK-8D0EA3654105: the auto set lacks R, the kept manual set holds both sides."""
        output_dir, _ = self._remove_ventricle(tmp_path)

        with open(output_dir.resolve() / DERIVATIVES_FOLDER / LABELLING_QC_FILENAME, newline="") as handle:
            rows = {row["participant_id"]: row for row in csv.DictReader(handle, delimiter="\t")}
        assert (rows["s1"]["qc"], rows["s1"]["reason"]) == ("1", ""), rows

    def test_remove_ventricle_reads_the_kept_labelling_session(self, tmp_path):
        """User decision 2026-12-04 17:09 (design Q2): remove_ventricle gets the session folder of the kept manual
        set, the folder the labelling_qc.tsv row reads, not the first default candidate holding a labelled graph."""
        _, recorder = self._remove_ventricle(tmp_path)

        assert recorder.sessions_by_subject == {"s1": ["default_session_manual"]}
