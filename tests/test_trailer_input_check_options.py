"""champollion-pipeline --trailer-input-check: forwarded to stage 1, off by default, stated in --help and docs/usage.md.

TASK-NTUI-BDRABCZUK-D4B212B06AC1 (perf, reference d39783b). Requirement ids are root ids.

REQ-NTUI-BDRABCZUK-3D7ECA99182F: the champollion-pipeline --help text of --trailer-input-check states that a gzip
file damaged before an intact size trailer gets qc 1.
REQ-NTUI-BDRABCZUK-94F6EA87D6BC: given --trailer-input-check, build_args of stage 1 holds --trailer-input-check.
REQ-NTUI-BDRABCZUK-EFD16E35A587: without it (and dataset.trailer_input_check left false), build_args leaves it out.
REQ-NTUI-BDRABCZUK-7590B7EBE1FB: the Stage 1 options table row states the damaged-stream blind spot.
REQ-NTUI-BDRABCZUK-C7CDB5204485: the champollion-pipeline Options table row: config key dataset.trailer_input_check,
default false.

Not named tests/test_docs_*.py: verify_ignore leaves those out of the full suite.
"""

import argparse
import logging
from pathlib import Path

import pytest

from champollion_pipeline.cli_options import add_config_arguments, apply_config_arguments
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
from champollion_pipeline.pipeline_stages import GenerateMorphologistGraphsStage
from tests.test_usage_stage1_njobs import USAGE, _section

FLAG = "--trailer-input-check"
ROW_START = f"| `{FLAG}`"
LOGGER_NAME = "champollion_pipeline.tests.trailer_input_check"


def _stage1_args(tmp_path, argv: list[str]) -> tuple[PipelineConfig, list[str]]:
    """The config after main.py's config arguments argv, and the stage 1 arguments it gives."""
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    args = parser.parse_args(argv)
    config = PipelineConfig(
        root_path=str(tmp_path),
        data_path=str(tmp_path / "data"),
        models_path=str(tmp_path / "models"),
        outputs_path=str(tmp_path / "outputs"),
    )
    config.dataset.input_path = str(tmp_path / "raw")  # noqa: V101
    config.dataset.datasets_root = str(tmp_path / "data" / "DS")  # noqa: V101
    apply_config_arguments(config, args)
    stage = GenerateMorphologistGraphsStage("generate_morphologist_graphs", config, logging.getLogger(LOGGER_NAME))
    return config, stage.build_args()


@pytest.mark.unit
def test_pipeline_forwards_trailer_input_check_to_stage1(tmp_path):
    """REQ-NTUI-BDRABCZUK-94F6EA87D6BC: the stage 1 parser then reads --trailer-input-check as on."""
    _, args = _stage1_args(tmp_path, [FLAG])

    assert FLAG in args
    script = GenerateMorphologistGraphs()
    script.parse_args(args)
    assert script.args.trailer_input_check is True


@pytest.mark.unit
def test_pipeline_leaves_trailer_input_check_out_by_default(tmp_path):
    """REQ-NTUI-BDRABCZUK-EFD16E35A587: no flag and the default config field (false)."""
    config, args = _stage1_args(tmp_path, [])

    assert config.dataset.trailer_input_check is False
    assert FLAG not in args


@pytest.mark.unit
def test_pipeline_help_states_damaged_stream_blind_spot():
    """REQ-NTUI-BDRABCZUK-3D7ECA99182F: the help names the size trailer and the damaged (or corrupt) stream.

    The config field name (dataset.trailer_input_check) is taken out first: the generic registry help names it, and
    its "trailer" must not count as the size trailer.
    """
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    actions = [action for action in parser._actions if FLAG in action.option_strings]
    assert len(actions) == 1, f"{len(actions)} {FLAG} options in the champollion-pipeline parser"

    help_text = (actions[0].help or "").lower().replace("trailer_input_check", "")

    assert "trailer" in help_text, help_text
    assert "damaged" in help_text or "corrupt" in help_text, help_text


def _row_cells(section: str) -> list[str]:
    """The cells of the one --trailer-input-check row of section."""
    rows = [line for line in section.splitlines() if line.startswith(ROW_START)]
    assert len(rows) == 1, f"{len(rows)} {FLAG} rows"
    return [cell.strip() for cell in rows[0].strip().strip("|").split("|")]


def _usage_text() -> str:
    return Path(USAGE).read_text(encoding="utf-8")


@pytest.mark.unit
def test_stage1_table_row_states_damaged_stream_blind_spot():
    """REQ-NTUI-BDRABCZUK-7590B7EBE1FB: Option | Argument | Default | Effect; the Effect cell names the blind spot."""
    effect = _row_cells(_section(_usage_text(), "## Stage 1", "## Stage 2"))[-1].lower()

    assert "trailer" in effect, effect
    assert "damaged" in effect or "corrupt" in effect, effect


@pytest.mark.unit
def test_pipeline_table_has_trailer_input_check_row_defaulting_to_false():
    """REQ-NTUI-BDRABCZUK-C7CDB5204485: Option | Argument | Default | Config key | Effect."""
    cells = _row_cells(_section(_usage_text(), "## champollion-pipeline reference", "## Stage 1"))

    assert cells[2].strip("`") == "false", cells
    assert "dataset.trailer_input_check" in cells[3], cells
