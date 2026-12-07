#!/usr/bin/env python3
"""Stage 2 input QC and the pre-check of main.py agree on the skeleton of a scan (TASK-SCANKEY-BDRABCZUK-82590C0656E7).

User decision 2026-12-07 (option "Align QC to scan folder"), Defect DEF-SCANKEY-BDRABCZUK-D7D443694A8E. Both count the
skeleton of a classic-layout scan only inside its folder <subject>/t1mri/<acquisition>. This file holds the test that
runs the pre-check of main.py (Orchestration layer: PipelineConfig, RunCorticalTilesStage); the input QC tests of the
same rule stay in tests/test_run_cortical_tiles_input_qc_skeleton_scan_folder.py (CorticalTiles layer), whose helpers
this file reuses. Trees are names-only with made-up subject ids; aims.read is stubbed. The Requirement ids are listed by
the red report of the Task.
"""

import logging
import re
from pathlib import Path

import pytest

from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.file_indexer.pipeline_checks import SubjectEligibilityChecker
from champollion_pipeline.pipeline_stages import RunCorticalTilesStage
from tests.stage2_skeletons import _stub_stage2_skeletons  # noqa: F401 - the fixture overrides the conftest stub
from tests.test_run_cortical_tiles_input_qc_skeleton_scan_folder import (
    CLASSIC_SK_FOLDER,
    CLASSIC_SUBJECT,
    _classic_tree_with_outside_skeleton,
    _run_qc,
)

pytestmark = pytest.mark.unit  # noqa: V107


def _pre_check(root: Path) -> dict[str, list[str]]:
    """Ineligible subjects of main.py's stage 2 pre-check on ``root``, {subject: missing patterns}."""
    config = PipelineConfig(root_path="/r", data_path="/r/data", models_path="/r/models", outputs_path="/r/outputs")
    config.dataset.path_to_graph = None  # noqa: V101 - graphs are found by stage 2's input QC
    config.dataset.path_sk_with_hull = CLASSIC_SK_FOLDER  # noqa: V101
    stage = RunCorticalTilesStage("run_cortical_tiles", config, logging.getLogger("pre_check_scan_folder"))
    report = SubjectEligibilityChecker(str(root), stage.required_file_patterns()).check_subject_patterns()
    return {scan.subject: patterns for scan, patterns in report.ineligible.items()}


def _missing_sides(patterns: list[str]) -> set[str]:
    """Hemispheres named by the missing patterns of the pre-check, whichever naming a pattern uses."""
    return {
        match[0] or match[1]
        for pattern in patterns
        for match in re.findall(r"/([LR])skeleton|hemi-([LR])_skeleton", pattern)
    }


@pytest.mark.parametrize("side", "LR")
def test_input_qc_and_pre_check_agree_on_a_skeleton_outside_the_scan_folder(tmp_path, side):
    """The input QC and the pre-check of main.py name the same subject and hemisphere as lacking its skeleton."""
    tree = _classic_tree_with_outside_skeleton(tmp_path, side)

    qc = _run_qc(tree, CLASSIC_SK_FOLDER)
    missing = _pre_check(tree)

    assert set(missing) == {name for name, (qc_value, _) in qc.items() if qc_value == 0} == {CLASSIC_SUBJECT}
    assert _missing_sides(missing[CLASSIC_SUBJECT]) == {side}
    assert qc[CLASSIC_SUBJECT] == (0, f"missing_skeleton_{side}")
