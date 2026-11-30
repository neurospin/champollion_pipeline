#!/usr/bin/env python3
"""Stage 2 input QC of a pipeline run on classic subjects holding acquisition folders other than default_acquisition.

TASK-ARGDISC-BDRABCZUK-9B90729D19E2, user decision 2026-11-30 12:15. With path_sk_with_hull or path_to_graph at its
DatasetConfig default value, stage 2's input QC looks for a classic subject's skeletons and graphs in the
<subject>/t1mri/<acquisition>/default_analysis folders, and its skeleton exclusion names the acquisition folders it
searched. Each test takes the values stage 2 gets from RunCorticalTilesStage.build_args, so it holds wherever the rule
sits. Trees are names-only (empty files) with made-up subject ids; aims.read is stubbed. The Requirement ids are listed
by the red report.
"""

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from champollion_pipeline import run_cortical_tiles_inputs as inputs
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.file_indexer.pipeline_checks import FileIndexStageIndexer
from champollion_pipeline.pipeline_stages import RunCorticalTilesStage
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.run_cortical_tiles_graphs import list_subject_graphs
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from tests.classic_acquisition_fixtures import (
    ANALYSIS,
    DEFAULT_GRAPH_FOLDER,
    DISCOVERY_GRAPH_FOLDER,
    SIDES,
    SUBJECTS,
    VISITS,
    _add_scan,
    _touch,
)
from tests.stage2_skeletons import (  # noqa: F401 - the fixture overrides the conftest stub in this file
    _stub_stage2_skeletons,
    skeleton_volume,
)

pytestmark = pytest.mark.unit  # noqa: V107

STAGE2_LOGGER = "champollion_pipeline.run_cortical_tiles"


def _stage2_option(name: str, *, graph_discovery: bool = True) -> str | None:
    """Value of ``--<name>`` that a pipeline run whose paths hold their default values passes stage 2; None if absent.

    ``graph_discovery``: path_to_graph None, as path inference sets it for a Morphologist input.
    """
    config = PipelineConfig(root_path="/r", data_path="/r/data", models_path="/r/models", outputs_path="/r/outputs")
    if graph_discovery:
        config.dataset.path_to_graph = None  # noqa: V101 - graphs are found by stage 2's input QC
    args = RunCorticalTilesStage("run_cortical_tiles", config, logging.getLogger("qc_acquisition")).build_args()
    prefix = f"--{name}="
    return next((arg[len(prefix) :] for arg in args if arg.startswith(prefix)), None)


def _run_qc(root: Path, *, graph_discovery: bool = True) -> dict[str, tuple[int, str]]:
    """Input QC rows of ``root`` as {subject: (qc, reason)}, on the stage 2 options of a default pipeline run."""
    path_to_graph = None if graph_discovery else _stage2_option("path_to_graph", graph_discovery=False)
    listing = None
    if graph_discovery:
        listing = list_subject_graphs(str(root), None, FileIndexStageIndexer("").discover_graphs)
    path_sk_with_hull = _stage2_option("path_sk_with_hull", graph_discovery=graph_discovery)
    with patch.object(inputs.aims, "read", return_value=skeleton_volume()):
        rows = inputs.fetch_input_qc_rows(str(root), path_to_graph, None, False, False, path_sk_with_hull, listing)
    return {row["participant_id"]: (row["qc"], row["reason"]) for row in rows}


# ====== default skeleton folders: <subject>/t1mri/<acquisition>/default_analysis/segmentation ======


@pytest.mark.parametrize("acquisitions", [("default_acquisition",), VISITS], ids=["default_acquisition", "visits"])
def test_input_qc_finds_default_skeletons_in_acquisition_folders(tmp_path, acquisitions):
    """Subjects whose acquisition folders hold both skeletons in their segmentation folders pass, whatever the names."""
    for subject in SUBJECTS:
        for acquisition in acquisitions:
            _add_scan(tmp_path, subject, acquisition)

    rows = _run_qc(tmp_path)

    assert rows == {subject: (1, "") for subject in SUBJECTS}


def test_input_qc_ignores_a_skeleton_outside_the_segmentation_folder(tmp_path):
    """A classic-named skeleton elsewhere in an acquisition folder does not stand in for the segmentation one."""
    _add_scan(tmp_path, "aa01", "3TV0", skeleton_folder=f"{ANALYSIS}/elsewhere")

    rows = _run_qc(tmp_path)

    assert rows == {"aa01": (0, "missing_skeleton_L;missing_skeleton_R")}


# ====== default graph folders: <subject>/t1mri/<acquisition>/default_analysis/folds/3.3/base ======


@pytest.mark.parametrize("acquisitions", [("default_acquisition",), VISITS], ids=["default_acquisition", "visits"])
def test_input_qc_finds_default_graphs_in_acquisition_folders(tmp_path, acquisitions):
    """With path_to_graph at its default value, the graphs of an acquisition's default graph folder are found."""
    for subject in SUBJECTS:
        for acquisition in acquisitions:
            _add_scan(tmp_path, subject, acquisition, graph_folder=DEFAULT_GRAPH_FOLDER)

    rows = _run_qc(tmp_path, graph_discovery=False)

    assert rows == {subject: (1, "") for subject in SUBJECTS}


@pytest.mark.parametrize("side", SIDES)
def test_input_qc_ignores_a_graph_outside_the_default_graph_folder(tmp_path, side):
    """A graph in another folds folder of the acquisition does not stand in for the default graph folder's one."""
    _add_scan(tmp_path, "aa01", "3TV0", graph_folder=DEFAULT_GRAPH_FOLDER, graphs=SIDES.replace(side, ""))
    _touch(tmp_path / "aa01" / "t1mri" / "3TV0" / DISCOVERY_GRAPH_FOLDER / f"{side}aa01.arg")

    rows = _run_qc(tmp_path, graph_discovery=False)

    assert rows == {"aa01": (0, f"missing_graph_{side}")}


# ====== the skeleton exclusion names the <subject>/t1mri/<acquisition> folders searched ======


def test_input_qc_skeleton_exclusion_names_the_searched_acquisition_folders(tmp_path, pipeline_caplog):
    """The ERROR record of a subject excluded for its skeletons names each acquisition folder of that subject."""
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    for acquisition in VISITS:
        _add_scan(input_dir, "aa01", acquisition, skeletons="")
    (output_dir / DERIVATIVES_FOLDER).mkdir(parents=True)
    script = RunCorticalTiles()
    script.parse_args([str(input_dir), str(output_dir), f"--path_sk_with_hull={_stage2_option('path_sk_with_hull')}"])
    listing = list_subject_graphs(str(input_dir), None, FileIndexStageIndexer("").discover_graphs)

    script._write_input_qc(str(input_dir), str(output_dir), "", listing)

    errors = [r.getMessage() for r in pipeline_caplog.records if r.name == STAGE2_LOGGER and r.levelno == logging.ERROR]
    exclusions = [text for text in errors if "aa01" in text and "skeleton" in text]
    assert len(exclusions) == 1
    for acquisition in VISITS:
        assert f"aa01/t1mri/{acquisition}" in exclusions[0]
