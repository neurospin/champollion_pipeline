#!/usr/bin/env python3
"""Stage 2 input QC of a pipeline run on classic subjects holding acquisition folders other than default_acquisition.

TASK-ARGDISC-BDRABCZUK-9B90729D19E2, user decision 2026-11-30 12:15. With path_to_graph at its DatasetConfig default
value, stage 2's input QC looks for a classic subject's graphs in the <subject>/t1mri/<acquisition>/default_analysis
folders. Each test takes the value stage 2 gets from RunCorticalTilesStage.build_args, so it holds wherever the rule
sits. Trees are names-only (empty files) with made-up subject ids. The Requirement ids are listed by the red report.
The skeleton tests of this file went with the skeleton check (TASK-HULLDROP-BDRABCZUK-D7C19452BBC0).

TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F, user decision 2026-12-03 10:45 (Q2): the input_qc.tsv rows of classic subject
folders are keyed by the scan key, as in BIDS mode; the expected row ids are cortical_tiles' session keys of the
checkout (_crop_key), never restated here.
"""

import logging
from pathlib import Path

import pytest

from champollion_pipeline import run_cortical_tiles_inputs as inputs
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.pipeline_stages import RunCorticalTilesStage
from tests.classic_acquisition_fixtures import (
    DEFAULT_GRAPH_FOLDER,
    DISCOVERY_GRAPH_FOLDER,
    NAMED_ACQUISITIONS,
    SIDES,
    SUBJECTS,
    _add_scan,
    _touch,
)
from tests.test_run_cortical_tiles_classic_scan_qc import _crop_key

pytestmark = pytest.mark.unit  # noqa: V107


def _default_path_to_graph() -> str:
    """The --path-to-graph value that a pipeline run whose paths hold their default values passes stage 2."""
    config = PipelineConfig(root_path="/r", data_path="/r/data", models_path="/r/models", outputs_path="/r/outputs")
    args = RunCorticalTilesStage("run_cortical_tiles", config, logging.getLogger("qc_acquisition")).build_args()
    prefix = "--path-to-graph="
    return next(arg[len(prefix) :] for arg in args if arg.startswith(prefix))


def _run_qc(root: Path) -> dict[str, tuple[int, str]]:
    """Input QC rows of ``root`` as {subject: (qc, reason)}, on the --path-to-graph of a default pipeline run."""
    rows = inputs.fetch_input_qc_rows(str(root), _default_path_to_graph(), None, False, False)
    return {row["participant_id"]: (row["qc"], row["reason"]) for row in rows}


# ====== default graph folders: <subject>/t1mri/<acquisition>/default_analysis/folds/3.3/base ======


@pytest.mark.parametrize(
    "acquisitions", [("default_acquisition",), NAMED_ACQUISITIONS], ids=["default_acquisition", "named_acquisitions"]
)
def test_input_qc_finds_default_graphs_in_acquisition_folders(tmp_path, acquisitions):
    """With path_to_graph at its default value, the graphs of an acquisition's default graph folder are found."""
    for subject in SUBJECTS:
        for acquisition in acquisitions:
            _add_scan(tmp_path, subject, acquisition, graph_folder=DEFAULT_GRAPH_FOLDER)

    rows = _run_qc(tmp_path)

    keys = {_crop_key(tmp_path, subject, name, DEFAULT_GRAPH_FOLDER) for subject in SUBJECTS for name in acquisitions}
    assert rows == {key: (1, "") for key in keys}


@pytest.mark.parametrize("side", SIDES)
def test_input_qc_ignores_a_graph_outside_the_default_graph_folder(tmp_path, side):
    """A graph in another folds folder of the acquisition does not stand in for the default graph folder's one."""
    _add_scan(tmp_path, "aa01", "3TV0", graph_folder=DEFAULT_GRAPH_FOLDER, graphs=SIDES.replace(side, ""))
    _touch(tmp_path / "aa01" / "t1mri" / "3TV0" / DISCOVERY_GRAPH_FOLDER / f"{side}aa01.arg")

    rows = _run_qc(tmp_path)

    assert rows == {_crop_key(tmp_path, "aa01", "3TV0", DEFAULT_GRAPH_FOLDER): (0, f"missing_graph_{side}")}
