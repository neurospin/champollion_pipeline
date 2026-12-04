#!/usr/bin/env python3
"""Pre-check of main.py on classic scans held in acquisition folders other than default_acquisition.

TASK-ARGDISC-BDRABCZUK-9B90729D19E2, user decision 2026-11-30 12:15. A classic Morphologist tree may hold several
acquisition folders per subject (such as 3TV0 .. 3TV10): <subject>/t1mri/<acquisition>/default_analysis/...
When path_sk_with_hull or path_to_graph holds its DatasetConfig default value, the stage 2 pre-check looks for a scan's
skeletons and graphs inside that scan's own acquisition folder, and its WARNING names a scan with its acquisition.
Trees are names-only (empty files) with made-up subject ids. The Requirement ids are listed by the red report.
"""

import logging
from pathlib import Path

import pytest

from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.file_indexer.pipeline_checks import FileIndexStageIndexer, SubjectEligibilityChecker
from champollion_pipeline.pipeline_stages import RunCorticalTilesStage
from tests.classic_acquisition_fixtures import (
    ANALYSIS,
    DEFAULT_GRAPH_FOLDER,
    NAMED_ACQUISITIONS,
    SIDES,
    SUBJECTS,
    _add_scan,
)

pytestmark = pytest.mark.unit  # noqa: V107

CHECKS_LOGGER = "champollion_pipeline.file_indexer.pipeline_checks"


def _config(*, graph_discovery: bool = True) -> PipelineConfig:
    """A pipeline config whose path_sk_with_hull holds its default value; path_to_graph None (graph discovery, as path
    inference sets it for a Morphologist input) or its default value."""
    config = PipelineConfig(root_path="/r", data_path="/r/data", models_path="/r/models", outputs_path="/r/outputs")
    if graph_discovery:
        config.dataset.path_to_graph = None  # noqa: V101 - graphs are found by stage 2's input QC
    return config


def _patterns(config: PipelineConfig) -> list[str]:
    stage = RunCorticalTilesStage("run_cortical_tiles", config, logging.getLogger("pre_check_acquisition"))
    return stage.required_file_patterns()


def _pre_check(root: Path, config: PipelineConfig) -> tuple[set[tuple[str, str]], dict[tuple[str, str], list[str]]]:
    """Eligible scans and ineligible scans with their missing texts, scans as (subject, acquisition)."""
    report = SubjectEligibilityChecker(str(root), _patterns(config), bids=False).check_subject_patterns()
    eligible = {(scan.subject, scan.acquisition) for scan in report.eligible}
    ineligible = {(scan.subject, scan.acquisition): missing for scan, missing in report.ineligible.items()}
    return eligible, ineligible


# ====== default skeleton folder: <subject>/t1mri/<acquisition>/default_analysis/segmentation ======


@pytest.mark.parametrize(
    "acquisitions", [("default_acquisition",), NAMED_ACQUISITIONS], ids=["default_acquisition", "named_acquisitions"]
)
def test_pre_check_finds_default_skeletons_in_each_acquisition_folder(tmp_path, acquisitions):
    """Every scan holding both skeletons in its own segmentation folder is eligible, whatever the folder name."""
    for subject in SUBJECTS:
        for acquisition in acquisitions:
            _add_scan(tmp_path, subject, acquisition)

    eligible, ineligible = _pre_check(tmp_path, _config())

    assert ineligible == {}
    assert eligible == {(subject, acquisition) for subject in SUBJECTS for acquisition in acquisitions}


@pytest.mark.parametrize("side", SIDES)
def test_pre_check_ignores_a_skeleton_of_another_acquisition_folder(tmp_path, side):
    """A scan lacking a skeleton in its own folder is ineligible though another acquisition of the subject holds one."""
    _add_scan(tmp_path, "aa01", "3TV0")
    _add_scan(tmp_path, "aa01", "3TV1", skeletons=SIDES.replace(side, ""))

    eligible, ineligible = _pre_check(tmp_path, _config())

    assert eligible == {("aa01", "3TV0")}
    assert set(ineligible) == {("aa01", "3TV1")}
    assert len(ineligible[("aa01", "3TV1")]) == 1
    assert f"{side}skeleton" in ineligible[("aa01", "3TV1")][0]


def test_pre_check_ignores_a_skeleton_outside_the_segmentation_folder(tmp_path):
    """A classic-named skeleton elsewhere in the acquisition folder does not stand in for the segmentation one."""
    _add_scan(tmp_path, "aa01", "3TV0", skeleton_folder=f"{ANALYSIS}/elsewhere")

    eligible, ineligible = _pre_check(tmp_path, _config())

    assert eligible == set()
    assert set(ineligible) == {("aa01", "3TV0")}


# ====== default graph folder: <subject>/t1mri/<acquisition>/default_analysis/folds/3.3/base ======


@pytest.mark.parametrize(
    "acquisitions", [("default_acquisition",), NAMED_ACQUISITIONS], ids=["default_acquisition", "named_acquisitions"]
)
def test_pre_check_finds_default_graphs_in_each_acquisition_folder(tmp_path, acquisitions):
    """With path_to_graph at its default value, each scan's graphs are looked for in its own acquisition folder."""
    for subject in SUBJECTS:
        for acquisition in acquisitions:
            _add_scan(tmp_path, subject, acquisition, graph_folder=DEFAULT_GRAPH_FOLDER)

    eligible, ineligible = _pre_check(tmp_path, _config(graph_discovery=False))

    assert ineligible == {}
    assert eligible == {(subject, acquisition) for subject in SUBJECTS for acquisition in acquisitions}


@pytest.mark.parametrize("side", SIDES)
def test_pre_check_ignores_a_graph_of_another_acquisition_folder(tmp_path, side):
    """A scan lacking a graph in its own default graph folder is ineligible though another acquisition holds one."""
    _add_scan(tmp_path, "aa01", "3TV0", graph_folder=DEFAULT_GRAPH_FOLDER)
    _add_scan(tmp_path, "aa01", "3TV1", graph_folder=DEFAULT_GRAPH_FOLDER, graphs=SIDES.replace(side, ""))

    eligible, ineligible = _pre_check(tmp_path, _config(graph_discovery=False))

    assert eligible == {("aa01", "3TV0")}
    assert set(ineligible) == {("aa01", "3TV1")}
    assert len(ineligible[("aa01", "3TV1")]) == 1
    assert ineligible[("aa01", "3TV1")][0].endswith(f"/{side}*.arg")


# ====== the pre-check WARNING names a scan as <subject>/t1mri/<acquisition> ======


def test_pre_check_warning_names_the_scan_with_its_acquisition(tmp_path, pipeline_caplog):
    """Two ineligible scans of one subject are told apart in the WARNING by their acquisition folders."""
    for acquisition in NAMED_ACQUISITIONS:
        _add_scan(tmp_path, "aa01", acquisition, skeletons="")
    indexer = FileIndexStageIndexer("")

    indexer.index_pre("run_cortical_tiles", [str(tmp_path)], _patterns(_config()))

    records = [r for r in pipeline_caplog.records if r.name == CHECKS_LOGGER]
    warnings = [r.getMessage() for r in records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    for acquisition in NAMED_ACQUISITIONS:
        assert f"aa01/t1mri/{acquisition}" in warnings[0]
