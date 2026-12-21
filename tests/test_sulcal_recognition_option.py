"""champollion-pipeline runs stage 1 with sulcal recognition by default; --no-sulcal-recognition turns it off.

TASK-SULCALREC-BDRABCZUK-9971B14A684C (release 1.0.1). USER DECISIONS 2026-12-17 17:33 and 17:50: sulcal recognition
on by default with a --no-sulcal-recognition opt-out (config field dataset.sulcal_recognition), the old
--enable-sulcal-recognition option removed (exit status 2 naming the opt-out). USER DECISION 2026-12-21 10:53 (plan
Q4a): a --config file without the key, a 1.0.0 replay config among them, runs with recognition on.

The stage 1 script's own --no-sulcal-recognition option belongs to TASK-SULCALREC-BDRABCZUK-AB850FC13945; these tests
read only the arguments champollion-pipeline builds for it, never its parser. Requirement ids are root ids:

- REQ-SULCALREC-BDRABCZUK-EAE7EF52F882: the default of dataset.sulcal_recognition is true.
- REQ-SULCALREC-BDRABCZUK-05C416F01D26: --no-sulcal-recognition sets dataset.sulcal_recognition to false.
- REQ-SULCALREC-BDRABCZUK-DA4C0DCD814D: field false: the sequential stage 1 arguments hold --no-sulcal-recognition.
- REQ-SULCALREC-BDRABCZUK-2E74EA910777: field true: the sequential stage 1 arguments hold no --no-sulcal-recognition.
- REQ-SULCALREC-BDRABCZUK-3E2A0FE0D02C: field false: the streaming Morphologist arguments of a raw scan hold
  --no-sulcal-recognition.
- REQ-SULCALREC-BDRABCZUK-13600A368779: field true: the streaming Morphologist arguments of a raw scan hold no
  --no-sulcal-recognition.
- REQ-SULCALREC-BDRABCZUK-F602747F97E7: the replay config holds dataset.sulcal_recognition with the run's value.
- REQ-SULCALREC-BDRABCZUK-48D46474B088: a --config file without the key gives dataset.sulcal_recognition true.
- REQ-SULCALREC-BDRABCZUK-557F8249D847: --enable-sulcal-recognition: exit status 2, no pipeline stage run.
- REQ-SULCALREC-BDRABCZUK-86422AF5EA66: --enable-sulcal-recognition: one ERROR record naming it and
  --no-sulcal-recognition.
- REQ-SULCALREC-BDRABCZUK-208307A38287: README.md options row of --no-sulcal-recognition: Default on.
- REQ-SULCALREC-BDRABCZUK-89C7D6D74B42, -CFF20E198C7F: docs/usage.md reference row of --no-sulcal-recognition: Default
  true, Config key dataset.sulcal_recognition.

Not named tests/test_docs_*.py: verify_ignore leaves those out of the full suite.
"""

import argparse
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

import champollion_pipeline.streaming.stages as streaming_stages
from champollion_pipeline.cli_options import add_config_arguments, apply_config_arguments
from champollion_pipeline.config import ConfigLoader, DatasetConfig, PipelineConfig
from champollion_pipeline.pipeline_stages import GenerateMorphologistGraphsStage
from champollion_pipeline.replay_config import write_replay_config
from tests.main_input_autodetect_harness import (
    STAGE1,
    _batch,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _t1_dataset,
)
from tests.main_run_recorders import MODES, batch_exit_status, in_mode, recorded_runs
from tests.main_stage_helpers import fake_script
from tests.test_usage_stage1_njobs import _section

pytestmark = pytest.mark.unit  # noqa: V107

OPT_OUT = "--no-sulcal-recognition"
REMOVED_OPTION = "--enable-sulcal-recognition"
FIELD = "sulcal_recognition"
CONFIG_KEY = f"dataset.{FIELD}"
LOGGER_NAME = "champollion_pipeline.tests.sulcal_recognition_option"
REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
USAGE = REPO / "docs" / "usage.md"
README_TABLE_START = "<summary>All champollion-pipeline options</summary>"
README_TABLE_END = "</details>"


def _config(tmp_path: Path, dataset: DatasetConfig) -> PipelineConfig:
    """PipelineConfig of ``dataset`` with its input and datasets root set below ``tmp_path``."""
    config = PipelineConfig(
        root_path=str(tmp_path),
        data_path=str(tmp_path / "data"),
        models_path=str(tmp_path / "models"),
        outputs_path=str(tmp_path / "outputs"),
        dataset=dataset,
    )
    config.dataset.input_path = str(tmp_path / "raw")  # noqa: V101
    config.dataset.datasets_root = str(tmp_path / "data" / "DS")  # noqa: V101
    return config


def _stage1_args(config: PipelineConfig) -> list[str]:
    """The stage 1 arguments a sequential run of ``config`` builds."""
    stage = GenerateMorphologistGraphsStage(STAGE1, config, logging.getLogger(LOGGER_NAME))
    return stage.build_args()


def _streaming_morphologist_args(monkeypatch, tmp_path: Path, dataset: DatasetConfig) -> list[str]:
    """The Morphologist arguments the streaming run gives one raw scan of ``dataset``."""
    raw_scan = tmp_path / "raw" / "sub-SUBJ_9631decb.nii.gz"
    raw_scan.parent.mkdir(parents=True, exist_ok=True)
    raw_scan.write_bytes(b"synthetic")
    dataset.datasets_root = str(tmp_path / "data" / "DS")  # noqa: V101
    argv: dict[str, list[str]] = {}
    monkeypatch.setattr(streaming_stages, "GenerateMorphologistGraphs", fake_script(argv, STAGE1))
    streaming_stages.run_morphologist_for_scan(str(raw_scan), MagicMock(), dataset)
    assert STAGE1 in argv, "the streaming run built no Morphologist arguments for the raw scan"
    return argv[STAGE1]


# ====================== The config field and its option ======================


def test_dataset_config_defaults_sulcal_recognition_to_true():
    """REQ-SULCALREC-BDRABCZUK-EAE7EF52F882.

    DatasetConfig, the dataset block of every config, holds sulcal_recognition true by default.
    """
    assert getattr(DatasetConfig(), FIELD, None) is True, f"DatasetConfig().{FIELD} is not True"


def test_no_sulcal_recognition_option_sets_field_false(tmp_path):
    """REQ-SULCALREC-BDRABCZUK-05C416F01D26.

    The registry option --no-sulcal-recognition writes false into dataset.sulcal_recognition.
    """
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    args, unknown = parser.parse_known_args([OPT_OUT])
    assert unknown == [], f"champollion-pipeline has no {OPT_OUT} option (left unparsed: {unknown})"
    config = _config(tmp_path, DatasetConfig())
    apply_config_arguments(config, args)
    assert getattr(config.dataset, FIELD, None) is False, f"{OPT_OUT} left {CONFIG_KEY} at its default"


# ====================== Sequential mode ======================


def test_stage1_args_hold_opt_out_when_field_false(tmp_path):
    """REQ-SULCALREC-BDRABCZUK-DA4C0DCD814D: the stage 1 arguments of a sequential run hold --no-sulcal-recognition."""
    args = _stage1_args(_config(tmp_path, DatasetConfig(sulcal_recognition=False)))
    assert OPT_OUT in args, f"stage 1 arguments with {CONFIG_KEY} false: {args}"


def test_main_passes_opt_out_to_stage1(monkeypatch, tmp_path):
    """REQ-SULCALREC-BDRABCZUK-DA4C0DCD814D end to end.

    Champollion-pipeline --no-sulcal-recognition on a T1 input gives stage 1 the opt-out.
    """
    module = _main_module_under_test(monkeypatch, tmp_path)
    _batch(monkeypatch)
    config = _stop_config(module, tmp_path, _t1_dataset(tmp_path))
    status, argv = _run_stages(module, monkeypatch, config, OPT_OUT)
    assert STAGE1 in argv, f"stage 1 did not run with {OPT_OUT} (exit status {status})"
    assert OPT_OUT in argv[STAGE1], f"stage 1 arguments: {argv[STAGE1]}"


def test_stage1_args_hold_no_opt_out_when_field_true(tmp_path):
    """REQ-SULCALREC-BDRABCZUK-2E74EA910777.

    The stage 1 arguments of a sequential run hold no --no-sulcal-recognition.
    """
    args = _stage1_args(_config(tmp_path, DatasetConfig(sulcal_recognition=True)))
    assert OPT_OUT not in args, f"stage 1 arguments with {CONFIG_KEY} true: {args}"


# ====================== Streaming mode ======================


def test_streaming_morphologist_args_hold_opt_out_when_field_false(monkeypatch, tmp_path):
    """REQ-SULCALREC-BDRABCZUK-3E2A0FE0D02C.

    The Morphologist arguments of a raw scan in streaming mode hold --no-sulcal-recognition.
    """
    args = _streaming_morphologist_args(monkeypatch, tmp_path, DatasetConfig(sulcal_recognition=False))
    assert OPT_OUT in args, f"streaming Morphologist arguments with {CONFIG_KEY} false: {args}"


def test_streaming_morphologist_args_hold_no_opt_out_when_field_true(monkeypatch, tmp_path):
    """REQ-SULCALREC-BDRABCZUK-13600A368779.

    The Morphologist arguments of a raw scan in streaming mode hold no --no-sulcal-recognition.
    """
    args = _streaming_morphologist_args(monkeypatch, tmp_path, DatasetConfig(sulcal_recognition=True))
    assert OPT_OUT not in args, f"streaming Morphologist arguments with {CONFIG_KEY} true: {args}"
    assert REMOVED_OPTION not in args, f"streaming Morphologist arguments hold the removed option: {args}"


# ====================== Replay config and --config files ======================


@pytest.mark.parametrize("value", [True, False], ids=["on", "off"])
def test_replay_config_keeps_sulcal_recognition(tmp_path, value):
    """REQ-SULCALREC-BDRABCZUK-F602747F97E7.

    The replay file holds dataset.sulcal_recognition with the run's value, and reads back to it.
    """
    config = _config(tmp_path, DatasetConfig(sulcal_recognition=value))
    config.log_dir = str(tmp_path / "logs")  # noqa: V101
    path = write_replay_config(config)
    written = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    assert written["dataset"].get(FIELD, "<missing>") is value, f"replay {CONFIG_KEY}: {written['dataset'].get(FIELD)}"
    assert getattr(ConfigLoader.load_from_yaml(path).dataset, FIELD) is value


def test_config_without_key_sets_sulcal_recognition_true(tmp_path):
    """REQ-SULCALREC-BDRABCZUK-48D46474B088.

    A --config file whose dataset block has no sulcal_recognition key (a 1.0.0 replay) reads as true.
    """
    path = tmp_path / "replay_1_0_0.yaml"
    path.write_text(yaml.safe_dump({"dataset": {"name": "DS", "bids": False}}), encoding="utf-8")
    config = ConfigLoader.load_from_yaml(str(path))
    assert getattr(config.dataset, FIELD, None) is True, f"{CONFIG_KEY} of a config without the key"
    assert OPT_OUT not in _stage1_args(_config(tmp_path, config.dataset))


# ====================== The removed --enable-sulcal-recognition option ======================


@pytest.fixture
def refused_run(monkeypatch, tmp_path):
    """A batch main.py run with the removed option, as a function of the mode: returns (exit status, runs started).

    The sequential and streaming runs of main.py are recorders; the input is a folder holding one T1 file.
    """
    module, started = recorded_runs(monkeypatch, tmp_path)

    def _run(mode: str) -> tuple[int, list[str]]:
        config = in_mode(_stop_config(module, tmp_path, _t1_dataset(tmp_path)), mode)
        return batch_exit_status(module, monkeypatch, config, REMOVED_OPTION), started

    return _run


@pytest.mark.parametrize("mode", MODES)
def test_enable_option_exits_2_without_running_a_stage(refused_run, mode):
    """REQ-SULCALREC-BDRABCZUK-557F8249D847: exit status 2, neither the sequential nor the streaming run started."""
    status, started = refused_run(mode)
    assert started == [], f"{REMOVED_OPTION} in {mode} mode started the {started} run (exit status {status})"
    assert status == 2, f"{REMOVED_OPTION} in {mode} mode: exit status {status}, expected 2"


@pytest.mark.parametrize("mode", MODES)
def test_enable_option_logs_one_error_naming_opt_out(refused_run, pipeline_caplog, mode):
    """REQ-SULCALREC-BDRABCZUK-86422AF5EA66: one ERROR record, naming the removed option and the opt-out."""
    refused_run(mode)
    errors = [record.getMessage() for record in pipeline_caplog.records if record.levelno == logging.ERROR]
    naming = [message for message in errors if REMOVED_OPTION in message and OPT_OUT in message]
    assert len(errors) == 1, f"{len(errors)} ERROR records in {mode} mode, expected 1: {errors}"
    assert naming == errors, f"the ERROR record does not name {REMOVED_OPTION} and {OPT_OUT}: {errors}"


# ====================== Documentation rows ======================


def _row_cells(section: str) -> list[str]:
    """The cells of the one row of section whose Option cell names --no-sulcal-recognition."""
    rows = [
        line
        for line in section.splitlines()
        if line.startswith("|") and f"`{OPT_OUT}`" in line.strip().strip("|").split("|")[0]
    ]
    assert len(rows) == 1, f"{len(rows)} {OPT_OUT} rows"
    return [cell.strip() for cell in rows[0].strip().strip("|").split("|")]


def _readme_options_table() -> str:
    """The README.md block of every champollion-pipeline option, from its summary line to the end of its details."""
    text = README.read_text(encoding="utf-8")
    start = text.index(README_TABLE_START)
    return text[start : text.index(README_TABLE_END, start)]


def _usage_reference() -> str:
    return _section(USAGE.read_text(encoding="utf-8"), "## champollion-pipeline reference", "## Stage 1")


def test_readme_row_defaults_to_on():
    """REQ-SULCALREC-BDRABCZUK-208307A38287: Option | Argument | Default | Meaning; the Default cell is on."""
    cells = _row_cells(_readme_options_table())
    assert cells[2].strip("`") == "on", cells


def test_usage_reference_row_defaults_to_true():
    """REQ-SULCALREC-BDRABCZUK-89C7D6D74B42.

    Option | Argument | Default | Config key | Effect; the Default cell is true.
    """
    cells = _row_cells(_usage_reference())
    assert cells[2].strip("`") == "true", cells


def test_usage_reference_row_names_config_key():
    """REQ-SULCALREC-BDRABCZUK-CFF20E198C7F: the Config key cell names dataset.sulcal_recognition."""
    cells = _row_cells(_usage_reference())
    assert CONFIG_KEY in cells[3], cells
