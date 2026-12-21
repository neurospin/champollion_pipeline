#!/usr/bin/env python3
"""Pre-check of main.py on a pure morphologist-cli tree (TASK-ARGDISC-BDRABCZUK-04D084972C8C, found at green).

A morphologist-cli tree (IDEASII) holds sub-<label>/ses-1/run-0/ana-0/... and no t1mri folder. The pre-check judges
scans <subject>/t1mri/<acquisition> only (SubjectEligibilityChecker.list_scans), so it lists no scan for such a tree,
though graph discovery finds its subjects. TASK-ARGDISC-BDRABCZUK-A12B4526C531 closes the gap: a subject with no
t1mri folder and a graph below it is listed as one scan (first session only, for now).
REQ-ARGDISC-BDRABCZUK-790E16CFDFD9 (2026-11-30) scopes that rule to non-BIDS mode, so these tests pass bids=False;
in BIDS mode a graph-only subject is one scan per session, run and analysis (REQ-ARGDISC-BDRABCZUK-A363EE15BE7F).
The skeleton tests of this file went with the skeleton check (TASK-HULLDROP-BDRABCZUK-D7C19452BBC0): the
pre-check requires no skeleton (tests/test_pipeline_checks_no_skeleton.py).
"""

import logging
from pathlib import Path

import pytest

from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.file_indexer.pipeline_checks import SubjectEligibilityChecker
from champollion_pipeline.pipeline_stages import RunCorticalTilesStage
from tests.morphologist_layout_fixtures import (
    CLASSIC_SUBJECTS,
    CLI_SUBJECTS,
    build_classic_tree,
    build_morphologist_cli_tree,
)

pytestmark = pytest.mark.unit  # noqa: V107


def test_pre_check_lists_the_subjects_of_a_pure_cli_tree(tmp_path):
    """Every subject graph discovery finds in a pure cli tree is judged by the pre-check, here as eligible."""
    root = build_morphologist_cli_tree(Path(tmp_path))
    config = PipelineConfig(root_path="/r", data_path="/r/data", models_path="/r/models", outputs_path="/r/outputs")
    config.dataset.path_to_graph = None  # noqa: V101 - graphs are found by stage 2's input QC
    stage = RunCorticalTilesStage("run_cortical_tiles", config, logging.getLogger("pre_check_pure_cli"))

    report = SubjectEligibilityChecker(str(root), stage.required_file_patterns(), bids=False).check_subject_patterns()

    assert sorted(scan.subject for scan in report.eligible) == sorted(CLI_SUBJECTS)
    assert report.ineligible == {}


def test_pre_check_lists_a_pure_cli_subject_once_with_its_subject_folder(tmp_path):
    """In non-BIDS mode, a pure cli subject is one scan, named by its subject folder, whatever sessions it holds."""
    root = build_morphologist_cli_tree(Path(tmp_path))
    (root / "sub-01" / "ses-2" / "run-0" / "ana-0" / "folds" / "3.1").mkdir(parents=True)
    (root / "sub-01" / "ses-2" / "run-0" / "ana-0" / "folds" / "3.1" / "sub-01_ses-2_run-0_hemi-L.arg").touch()

    scans = SubjectEligibilityChecker(str(root), [], bids=False).list_scans()

    assert [scan.subject for scan in scans] == sorted(CLI_SUBJECTS)
    assert {scan.acquisition for scan in scans} == {""}


def test_pre_check_lists_classic_and_pure_cli_subjects_of_a_mixed_tree(tmp_path):
    """Classic subjects keep one scan per t1mri acquisition; pure cli subjects join them as one scan each."""
    root = build_classic_tree(Path(tmp_path))
    build_morphologist_cli_tree(root)

    scans = SubjectEligibilityChecker(str(root), [], bids=False).list_scans()

    expected = [(subject, "default_acquisition") for subject in CLASSIC_SUBJECTS] + [
        (subject, "") for subject in CLI_SUBJECTS
    ]
    assert sorted((scan.subject, scan.acquisition) for scan in scans) == sorted(expected)


def test_pre_check_leaves_out_a_folder_without_graph_or_t1mri(tmp_path):
    """A subject folder holding neither a t1mri acquisition nor a graph gets no scan."""
    root = build_morphologist_cli_tree(Path(tmp_path))
    (root / "sub-99").mkdir()
    (root / "sub-99" / "notes.txt").touch()

    scans = SubjectEligibilityChecker(str(root), [], bids=False).list_scans()

    assert [scan.subject for scan in scans] == sorted(CLI_SUBJECTS)
