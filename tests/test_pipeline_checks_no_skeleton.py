#!/usr/bin/env python3
"""The stage 2 pre-check of main.py requires no skeleton (TASK-HULLDROP-BDRABCZUK-D7C19452BBC0).

User decision 2026-12-17 17:33 (verbatim answer "Drop it entirely"): the skeleton input QC goes, and with it the
skeleton patterns of the stage 2 pre-check; the graph patterns stay.

- REQ-HULLDROP-BDRABCZUK-D9FAA1D3E6B9: the stage 2 pre-check of main.py reports no skeleton file as missing.

Trees are names-only (tests/morphologist_layout_fixtures.py) with their skeleton files removed.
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

CLASSIC_GRAPH_PATH = "t1mri/default_acquisition/default_analysis/folds/3.1"
CLASSIC_SKELETON_PATH = "t1mri/default_acquisition/default_analysis/segmentation"
SKELETON_GLOBS = ("*skeleton*.nii.gz",)


def _stage_patterns(path_to_graph: str | None, path_sk_with_hull: str | None = None) -> list[str]:
    """Stage 2 patterns of the pre-check of main.py, for these two dataset paths (the second at its default if None)."""
    config = PipelineConfig(root_path="/r", data_path="/r/data", models_path="/r/models", outputs_path="/r/outputs")
    config.dataset.path_to_graph = path_to_graph  # noqa: V101
    if path_sk_with_hull is not None:
        config.dataset.path_sk_with_hull = path_sk_with_hull  # noqa: V101
    return RunCorticalTilesStage(
        "run_cortical_tiles", config, logging.getLogger("pre_check_no_skeleton")
    ).required_file_patterns()


def _remove_skeletons(root: Path) -> None:
    for pattern in SKELETON_GLOBS:
        for skeleton in sorted(root.rglob(pattern)):
            skeleton.unlink()


@pytest.mark.parametrize(
    ("path_to_graph", "path_sk_with_hull"),
    [
        pytest.param(None, None, id="graph-discovery-default-skeleton-path"),
        pytest.param(CLASSIC_GRAPH_PATH, CLASSIC_SKELETON_PATH, id="named-paths"),
    ],
)
def test_stage_2_requires_no_skeleton_pattern(path_to_graph, path_sk_with_hull):
    """No required pattern of stage 2 names a skeleton, whatever path_sk_with_hull holds."""
    patterns = _stage_patterns(path_to_graph, path_sk_with_hull)

    assert [pattern for pattern in patterns if "skeleton" in pattern] == []


def test_pre_check_passes_a_classic_scan_without_skeleton(tmp_path):
    """Classic scans holding both graphs and no skeleton file are eligible, none missing a file."""
    root = build_classic_tree(tmp_path / "classic")
    _remove_skeletons(root)
    checker = SubjectEligibilityChecker(str(root), _stage_patterns(CLASSIC_GRAPH_PATH, CLASSIC_SKELETON_PATH))

    report = checker.check_subject_patterns()

    assert report.ineligible == {}
    assert sorted(scan.subject for scan in report.eligible) == sorted(CLASSIC_SUBJECTS)


def test_pre_check_passes_a_cli_scan_without_skeleton(tmp_path):
    """morphologist-cli scans (no t1mri folder) holding their graphs and no skeleton file are eligible."""
    root = build_morphologist_cli_tree(tmp_path / "cli")
    _remove_skeletons(root)
    checker = SubjectEligibilityChecker(str(root), _stage_patterns(None), bids=False)

    report = checker.check_subject_patterns()

    assert report.ineligible == {}
    assert sorted(scan.subject for scan in report.eligible) == sorted(CLI_SUBJECTS)
