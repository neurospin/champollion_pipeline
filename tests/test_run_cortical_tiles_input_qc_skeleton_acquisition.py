#!/usr/bin/env python3
"""Stage 2 input QC of a pipeline run on classic subjects holding acquisition folders other than default_acquisition.

TASK-ARGDISC-BDRABCZUK-9B90729D19E2, user decision 2026-11-30 12:15. With path_sk_with_hull or path_to_graph at its
DatasetConfig default value, stage 2's input QC looks for a classic subject's skeletons and graphs in the
<subject>/t1mri/<acquisition>/default_analysis folders, and its skeleton exclusion names the acquisition folders it
searched. Each test takes the values stage 2 gets from RunCorticalTilesStage.build_args, so it holds wherever the rule
sits. Trees are names-only (empty files) with made-up subject ids; aims.read is stubbed. The Requirement ids are listed
by the red report.

TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F, user decision 2026-12-03 10:45 (Q2): the input_qc.tsv rows of classic subject
folders are keyed by the scan key, as in BIDS mode; the expected row ids are cortical_tiles' session keys of the
checkout (_crop_key), never restated here.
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
    NAMED_ACQUISITIONS,
    SIDES,
    SUBJECTS,
    _add_scan,
    _touch,
)
from tests.stage2_skeletons import (  # noqa: F401 - the fixture overrides the conftest stub in this file
    _stub_stage2_skeletons,
    skeleton_volume,
)
from tests.test_run_cortical_tiles_classic_scan_qc import _crop_key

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
    path_to_graph = None if graph_discovery else _stage2_option("path-to-graph", graph_discovery=False)
    listing = None
    if graph_discovery:
        listing = list_subject_graphs(str(root), None, FileIndexStageIndexer("").discover_graphs)
    path_sk_with_hull = _stage2_option("path-sk-with-hull", graph_discovery=graph_discovery)
    with patch.object(inputs.aims, "read", return_value=skeleton_volume()):
        rows = inputs.fetch_input_qc_rows(str(root), path_to_graph, None, False, False, path_sk_with_hull, listing)
    return {row["participant_id"]: (row["qc"], row["reason"]) for row in rows}


# ====== default skeleton folders: <subject>/t1mri/<acquisition>/default_analysis/segmentation ======


@pytest.mark.parametrize(
    "acquisitions", [("default_acquisition",), NAMED_ACQUISITIONS], ids=["default_acquisition", "named_acquisitions"]
)
def test_input_qc_finds_default_skeletons_in_acquisition_folders(tmp_path, acquisitions):
    """Scans whose acquisition folders hold both skeletons in their segmentation folders pass, whatever the names."""
    for subject in SUBJECTS:
        for acquisition in acquisitions:
            _add_scan(tmp_path, subject, acquisition)

    rows = _run_qc(tmp_path)

    keys = {_crop_key(tmp_path, subject, name, DISCOVERY_GRAPH_FOLDER) for subject in SUBJECTS for name in acquisitions}
    assert rows == {key: (1, "") for key in keys}


def test_input_qc_ignores_a_skeleton_outside_the_segmentation_folder(tmp_path):
    """A classic-named skeleton elsewhere in an acquisition folder does not stand in for the segmentation one."""
    _add_scan(tmp_path, "aa01", "3TV0", skeleton_folder=f"{ANALYSIS}/elsewhere")

    rows = _run_qc(tmp_path)

    assert rows == {
        _crop_key(tmp_path, "aa01", "3TV0", DISCOVERY_GRAPH_FOLDER): (0, "missing_skeleton_L;missing_skeleton_R")
    }


# ====== default graph folders: <subject>/t1mri/<acquisition>/default_analysis/folds/3.3/base ======


@pytest.mark.parametrize(
    "acquisitions", [("default_acquisition",), NAMED_ACQUISITIONS], ids=["default_acquisition", "named_acquisitions"]
)
def test_input_qc_finds_default_graphs_in_acquisition_folders(tmp_path, acquisitions):
    """With path_to_graph at its default value, the graphs of an acquisition's default graph folder are found."""
    for subject in SUBJECTS:
        for acquisition in acquisitions:
            _add_scan(tmp_path, subject, acquisition, graph_folder=DEFAULT_GRAPH_FOLDER)

    rows = _run_qc(tmp_path, graph_discovery=False)

    keys = {_crop_key(tmp_path, subject, name, DEFAULT_GRAPH_FOLDER) for subject in SUBJECTS for name in acquisitions}
    assert rows == {key: (1, "") for key in keys}


@pytest.mark.parametrize("side", SIDES)
def test_input_qc_ignores_a_graph_outside_the_default_graph_folder(tmp_path, side):
    """A graph in another folds folder of the acquisition does not stand in for the default graph folder's one."""
    _add_scan(tmp_path, "aa01", "3TV0", graph_folder=DEFAULT_GRAPH_FOLDER, graphs=SIDES.replace(side, ""))
    _touch(tmp_path / "aa01" / "t1mri" / "3TV0" / DISCOVERY_GRAPH_FOLDER / f"{side}aa01.arg")

    rows = _run_qc(tmp_path, graph_discovery=False)

    assert rows == {_crop_key(tmp_path, "aa01", "3TV0", DEFAULT_GRAPH_FOLDER): (0, f"missing_graph_{side}")}


# ====== the skeleton exclusion names the <subject>/t1mri/<acquisition> folders searched ======


def test_input_qc_skeleton_exclusion_names_the_searched_acquisition_folders(tmp_path, pipeline_caplog):
    """One ERROR record per excluded row (one per scan key of aa01), each acquisition folder of aa01 named in one."""
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    for acquisition in NAMED_ACQUISITIONS:
        _add_scan(input_dir, "aa01", acquisition, skeletons="")
    (output_dir / DERIVATIVES_FOLDER).mkdir(parents=True)
    script = RunCorticalTiles()
    script.parse_args([str(input_dir), str(output_dir), f"--path-sk-with-hull={_stage2_option('path-sk-with-hull')}"])
    listing = list_subject_graphs(str(input_dir), None, FileIndexStageIndexer("").discover_graphs)

    script._write_input_qc(str(input_dir), str(output_dir), "", listing)

    errors = [r.getMessage() for r in pipeline_caplog.records if r.name == STAGE2_LOGGER and r.levelno == logging.ERROR]
    exclusions = [text for text in errors if "aa01" in text and "skeleton" in text]
    rows = {_crop_key(input_dir, "aa01", acquisition, DISCOVERY_GRAPH_FOLDER) for acquisition in NAMED_ACQUISITIONS}
    assert len(exclusions) == len(rows), exclusions
    for acquisition in NAMED_ACQUISITIONS:
        assert [text for text in exclusions if f"aa01/t1mri/{acquisition}" in text] != [], exclusions
