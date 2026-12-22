"""The skeleton-with-hull path is gone from champollion-pipeline and stage 2 (TASK-HULLDROP-BDRABCZUK-B017A142A143).

Release 1.0.1. USER DECISION 2026-12-17 17:33: skeleton_with_hull dropped entirely. USER DECISION 2026-12-21 21:22 (3),
replacing the 10:53 exit status 2: --path-sk-with-hull typed on the command line of champollion-pipeline or
champollion-cortical-tiles gets one WARNING naming it removed and ignored; the option and its value are ignored and
the run goes on. Requirement ids are given in each test's docstring.

Old --config files and replay files holding dataset.path_sk_with_hull: tests/test_hulldrop_old_config.py.
A 1.0.0 pipeline_loop_2mm.json reused in place: tests/test_hulldrop_stale_crop_config.py.
Documentation and the e2e pipeline.yaml: tests/test_hulldrop_docs.py.
"""

import dataclasses
import importlib
import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from champollion_pipeline.config import DatasetConfig, PipelineConfig
from champollion_pipeline.path_inference import infer_paths
from champollion_pipeline.pipeline_stages import RunCorticalTilesStage
from champollion_pipeline.plan_mode import compute_plan_paths
from champollion_pipeline.replay_config import write_replay_config
from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.streaming import stages as streaming_stages
from champollion_pipeline.utils.input_kind import InputKind
from tests.main_input_autodetect_harness import STAGE2, _batch, _exit_status, _stop_config, _t1_dataset
from tests.main_run_recorders import MODES, in_mode, recorded_runs
from tests.stage2_layout import GRAPH_DIR, stage_dirs
from tests.streaming_fixtures import make_dataset, make_settings

pytestmark = pytest.mark.unit  # noqa: V107

REMOVED_OPTION = "--path-sk-with-hull"
REMOVED_UNDERSCORE_OPTION = "--path_sk_with_hull"
CROP_OPTION = "--path_sk_with_hull"
FIELD = "path_sk_with_hull"
CONFIG_KEY = f"dataset.{FIELD}"
CROP_CONFIG_KEY = "path_to_skeleton_with_hull"
CROP_CONFIG_NAME = "pipeline_loop_2mm.json"
OLD_VALUE = "t1mri/default_acquisition/default_analysis/segmentation"
LOGGER_NAME = "champollion_pipeline.tests.hulldrop_removed_option"
REPO = Path(__file__).resolve().parents[1]
CROP_SCRIPT_DIR = REPO / "external" / "cortical_tiles" / "cortical_tiles" / "brainvisa"


def _warnings(pipeline_caplog) -> list[str]:
    return [record.getMessage() for record in pipeline_caplog.records if record.levelno == logging.WARNING]


def _names_removed_option(message: str) -> bool:
    return REMOVED_OPTION in message and "removed" in message.lower() and "ignored" in message.lower()


def _option_warnings(pipeline_caplog) -> list[str]:
    """The WARNING records naming --path-sk-with-hull."""
    return [message for message in _warnings(pipeline_caplog) if REMOVED_OPTION in message]


# ====================== champollion-pipeline: the removed option ======================


@pytest.fixture
def ignored_option_run(monkeypatch, tmp_path):
    """A batch main.py run given --path-sk-with-hull, as a function of the mode: returns (exit status, runs started)."""
    module, started = recorded_runs(monkeypatch, tmp_path)

    def _run(mode: str) -> tuple[int | str | None, list[str]]:
        config = in_mode(_stop_config(module, tmp_path, _t1_dataset(tmp_path)), mode)
        _batch(monkeypatch)
        return _exit_status(module, monkeypatch, config, REMOVED_OPTION, OLD_VALUE), started

    return _run


@pytest.mark.parametrize("mode", MODES)
def test_pipeline_option_runs_the_pipeline(ignored_option_run, mode):
    """REQ-HULLDROP-BDRABCZUK-2CAA3F0B68E1 (root D24DA50249F8): the run of the mode starts, exit status 0."""
    status, started = ignored_option_run(mode)
    assert started == [mode], f"{REMOVED_OPTION} in {mode} mode started {started} (exit status {status})"
    assert status == 0, f"{REMOVED_OPTION} in {mode} mode: exit status {status}, expected 0"


@pytest.mark.parametrize("mode", MODES)
def test_pipeline_option_logs_one_warning_naming_it_removed(ignored_option_run, pipeline_caplog, mode):
    """REQ-HULLDROP-BDRABCZUK-20B7ABAAAF2B (root EA1DF6633B87): one WARNING naming it removed and ignored."""
    ignored_option_run(mode)
    warnings = _option_warnings(pipeline_caplog)
    assert len(warnings) == 1, f"{len(warnings)} WARNING records naming {REMOVED_OPTION} in {mode} mode: {warnings}"
    assert _names_removed_option(warnings[0]), f"the WARNING does not name it removed and ignored: {warnings[0]}"


# ====================== champollion-cortical-tiles: the removed option ======================


def _stage2_run(tmp_path: Path, *extra: str) -> tuple[int | str | None, int]:
    """Parse then run champollion-cortical-tiles on a one-subject input with ``extra`` arguments.

    Returns (exit status, None when the script returned without exiting; number of cortical_tiles commands run).
    """
    input_dir, output_dir = stage_dirs(tmp_path)
    script = RunCorticalTiles()
    with (
        patch.object(script, "validate_paths", return_value=True),
        patch.object(script, "execute_command", return_value=0) as execute,
    ):
        try:
            script.parse_args([str(input_dir), str(output_dir), "--path-to-graph", GRAPH_DIR, *extra])
            script.run()
        except SystemExit as stop:
            return stop.code, execute.call_count
    return None, execute.call_count


@pytest.mark.parametrize("option", [REMOVED_OPTION, REMOVED_UNDERSCORE_OPTION])
def test_stage2_option_runs_cortical_tiles(tmp_path, option):
    """REQ-HULLDROP-BDRABCZUK-B526797D9F10 (root B20B29524A48), both spellings."""
    status, commands = _stage2_run(tmp_path, option, OLD_VALUE)
    assert status is None, f"{option}: exit status {status}"
    assert commands > 0, f"{option}: no cortical_tiles command run"


@pytest.mark.parametrize("option", [REMOVED_OPTION, REMOVED_UNDERSCORE_OPTION])
def test_stage2_option_logs_one_warning_naming_it_removed(tmp_path, pipeline_caplog, option):
    """REQ-HULLDROP-BDRABCZUK-AEBF667DD4CC (root C3D3212234A6), both spellings."""
    _stage2_run(tmp_path, option, OLD_VALUE)
    warnings = _option_warnings(pipeline_caplog)
    assert len(warnings) == 1, f"{option}: {len(warnings)} WARNING records naming {REMOVED_OPTION}: {warnings}"
    assert _names_removed_option(warnings[0]), f"the WARNING does not name it removed and ignored: {warnings[0]}"


def test_stage2_parses_without_the_option():
    """REQ-HULLDROP-BDRABCZUK-1634E4D9FCF9."""
    args = RunCorticalTiles().parse_args(["/input", "/output", "--path-to-graph", GRAPH_DIR])
    assert args.path_to_graph == GRAPH_DIR


def test_crop_command_holds_no_hull_argument(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-9E9CB40FB29E."""
    input_dir, output_dir = stage_dirs(tmp_path)
    script = RunCorticalTiles()
    script.parse_args([str(input_dir), str(output_dir), "--path-to-graph", GRAPH_DIR])
    with (
        patch.object(script, "validate_paths", return_value=True),
        patch.object(script, "execute_command", return_value=0) as execute,
    ):
        script.run()
    commands = [call.args[0] for call in execute.call_args_list]
    assert commands, "champollion-cortical-tiles ran no cortical_tiles command"
    holding = [command for command in commands if CROP_OPTION in command]
    assert holding == [], f"cortical_tiles command(s) holding {CROP_OPTION}: {holding}"


def test_written_crop_config_holds_no_hull_key(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-A8F9A3D08EA8: first run into an empty folder."""
    input_dir, output_dir = stage_dirs(tmp_path)
    assert not (output_dir / CROP_CONFIG_NAME).exists()
    script = RunCorticalTiles()
    script.parse_args([str(input_dir), str(output_dir), "--path-to-graph", GRAPH_DIR])
    with (
        patch.object(script, "validate_paths", return_value=True),
        patch.object(script, "execute_command", return_value=0),
    ):
        script.run()
    written = json.loads((output_dir / CROP_CONFIG_NAME).read_text(encoding="utf-8"))
    assert CROP_CONFIG_KEY not in written, f"{CROP_CONFIG_NAME} holds {CROP_CONFIG_KEY}: {written[CROP_CONFIG_KEY]!r}"


# ====================== Stage 2 arguments built by champollion-pipeline ======================


def _pipeline_config(tmp_path: Path) -> PipelineConfig:
    config = PipelineConfig(
        root_path=str(tmp_path),
        data_path=str(tmp_path / "data"),
        models_path=str(tmp_path / "models"),
        outputs_path=str(tmp_path / "outputs"),
    )
    config.dataset.datasets_root = str(tmp_path / "data" / "DS")  # noqa: V101
    config.dataset.morphologist_graphs = str(tmp_path / "morphologist")  # noqa: V101
    return config


def _holding_option(args: list[str]) -> list[str]:
    return [arg for arg in args if arg.split("=", 1)[0] in (REMOVED_OPTION, REMOVED_UNDERSCORE_OPTION)]


def test_sequential_stage2_args_hold_no_option(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-5B17026FF627."""
    stage = RunCorticalTilesStage(STAGE2, _pipeline_config(tmp_path), logging.getLogger(LOGGER_NAME))
    holding = _holding_option(stage.build_args())
    assert holding == [], f"sequential stage 2 arguments hold {holding}"


def test_streaming_stage2_args_hold_no_option(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-9A6D19DB90E7."""
    subjects = tmp_path / "subjects"
    subjects.mkdir()
    dataset = make_dataset(tmp_path, path_to_graph="t1mri/default_acquisition/default_analysis/folds/3.3/base")
    argv = streaming_stages._cortical_tiles_argv("in", "out", make_settings(tmp_path, subjects), dataset)
    holding = _holding_option(argv)
    assert holding == [], f"streaming stage 2 arguments hold {holding}"


# ====================== The config field, path inference, replay and plan ======================


def test_dataset_config_has_no_hull_field():
    """REQ-HULLDROP-BDRABCZUK-274E4F34B777."""
    names = [config_field.name for config_field in dataclasses.fields(DatasetConfig)]
    assert FIELD not in names, f"DatasetConfig holds the field {FIELD}"


def test_infer_paths_sets_no_hull_attribute(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-F2C0B0013B9B, for a T1 input."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "sub-SUBJ_9631decb.nii.gz").write_bytes(b"synthetic")
    result = infer_paths(PipelineConfig(), str(raw), InputKind.T1)
    assert not hasattr(result.dataset, FIELD), f"infer_paths set {FIELD} to {getattr(result.dataset, FIELD)!r}"


def test_replay_file_holds_no_hull_key(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-92550C86B8B1."""
    config = _pipeline_config(tmp_path)
    config.log_dir = str(tmp_path / "logs")  # noqa: V101
    written = yaml.safe_load(Path(write_replay_config(config)).read_text(encoding="utf-8"))
    assert FIELD not in written["dataset"], f"the replay file holds {CONFIG_KEY}: {written['dataset'][FIELD]!r}"


def test_plan_paths_hold_no_hull_key(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-9CCF403255D8."""
    paths = compute_plan_paths(_pipeline_config(tmp_path))
    assert FIELD not in paths, f"the --plan paths object holds {FIELD}: {paths[FIELD]!r}"


# ====================== The pinned cortical_tiles ======================


def test_pinned_cortical_tiles_parses_without_hull_option(monkeypatch):
    """REQ-HULLDROP-BDRABCZUK-A9C298E52B42: the gitlink's generate_sulcal_regions parser."""
    monkeypatch.syspath_prepend(str(CROP_SCRIPT_DIR))
    module = importlib.import_module("generate_sulcal_regions")
    assert Path(module.__file__).resolve().parent == CROP_SCRIPT_DIR.resolve(), module.__file__
    params = module.parse_args(["-d", "D", "--path_to_graph", "G"])
    assert params is not None
