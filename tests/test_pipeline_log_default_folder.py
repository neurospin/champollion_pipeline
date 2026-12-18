"""Default folder of main.py's own log files: <datasets_root>/derivatives/.log, else <outputs_path>/.log.

pipeline.log, the replay file, the scan choices file and the streaming worker and consumer logs go, when log_dir is
empty, to the derivatives/.log folder of dataset.datasets_root (the folder of main.py's bare --log run log), else, when
datasets_root is empty too, to the .log folder of outputs_path; never to the current working directory. A non-empty
log_dir still wins (TASK-EMBSKIP-BDRABCZUK-900432676EA3). User decisions 2026-12-17 17:30 and 17:35 (Q2),
TASK-LOGDEFAULT-BDRABCZUK-74919FDD8DF4.
"""

import logging
import os
from pathlib import Path

import pytest

from champollion_pipeline import replay_config
from champollion_pipeline.cli import PipelineOrchestrator
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.replay_config import write_replay_config
from champollion_pipeline.scan_choice import write_answers
from champollion_pipeline.streaming.settings import StreamingSettings

_LOGGER_NAME = "champollion_pipeline"


@pytest.fixture
def working_dir(tmp_path, monkeypatch) -> Path:
    """A fresh working directory, apart from the outputs folder of the run."""
    folder = tmp_path / "cwd"
    folder.mkdir()
    monkeypatch.chdir(folder)
    return Path.cwd()


@pytest.fixture
def pipeline_logger():
    """The pipeline logger, its handlers and propagate flag restored (and new file handlers closed) after the test."""
    logger = logging.getLogger(_LOGGER_NAME)
    saved_handlers, saved_propagate, saved_level = list(logger.handlers), logger.propagate, logger.level
    yield logger
    for handler in logger.handlers:
        if handler not in saved_handlers:
            handler.close()
    logger.handlers = saved_handlers
    logger.propagate = saved_propagate
    logger.setLevel(saved_level)


def _make_config(tmp_path: Path, log_dir: str = "", datasets_root: str | None = None) -> PipelineConfig:
    """A config with file logging on, no console logging, outputs and dataset folders outside the working directory.

    datasets_root None: tmp_path/dataset; "" leaves dataset.datasets_root empty.
    """
    config = PipelineConfig(
        outputs_path=str(tmp_path / "outputs"), log_dir=log_dir, log_to_file=True, log_to_console=False
    )
    config.dataset.datasets_root = str(tmp_path / "dataset") if datasets_root is None else datasets_root
    return config


def _root_logs(tmp_path: Path) -> Path:
    """<datasets_root>/derivatives/.log of the configs _make_config builds."""
    return tmp_path / "dataset" / "derivatives" / ".log"


def _outputs_logs(tmp_path: Path) -> Path:
    """<outputs_path>/.log of the configs _make_config builds."""
    return tmp_path / "outputs" / ".log"


def _pipeline_log_folder(config: PipelineConfig) -> Path:
    """The folder of the pipeline.log file handler PipelineOrchestrator sets up for config."""
    orchestrator = PipelineOrchestrator(config)
    paths = [
        Path(handler.baseFilename)
        for handler in orchestrator.logger.handlers
        if isinstance(handler, logging.FileHandler)
    ]
    assert [path.name for path in paths] == ["pipeline.log"]
    return paths[0].parent


# ---- log_dir empty, datasets_root non-empty: <datasets_root>/derivatives/.log ----


def test_pipeline_log_defaults_to_datasets_root_derivatives_log_folder(tmp_path, working_dir, pipeline_logger):
    """REQ: log_to_file set, an empty log_dir, a datasets_root: pipeline.log in <datasets_root>/derivatives/.log."""
    assert _pipeline_log_folder(_make_config(tmp_path)) == _root_logs(tmp_path)
    assert not (working_dir / ".log").exists()


def test_replay_file_defaults_to_datasets_root_derivatives_log_folder(tmp_path, working_dir):
    """REQ: an empty log_dir, a datasets_root: the replay file in <datasets_root>/derivatives/.log."""
    replay = Path(write_replay_config(_make_config(tmp_path)))

    assert replay.parent == _root_logs(tmp_path)
    assert replay.is_file()
    assert not (working_dir / ".log").exists()


def test_scan_choices_file_defaults_to_datasets_root_derivatives_log_folder(tmp_path, working_dir):
    """REQ: an empty log_dir, a datasets_root: the scan choices file in <datasets_root>/derivatives/.log."""
    config = _make_config(tmp_path)

    write_answers(config, {})

    choices = Path(config.dataset.scan_choices)
    assert choices.parent == _root_logs(tmp_path)
    assert choices.is_file()
    assert not (working_dir / ".log").exists()


def test_streaming_logs_default_to_datasets_root_derivatives_log_folder(tmp_path, working_dir):
    """REQ: no --log, empty log_dir, a datasets_root: worker and consumer logs in <datasets_root>/derivatives/.log."""
    config = _make_config(tmp_path)
    assert config.log is None

    log_dir = StreamingSettings.compute_log_dir(config, None)

    assert Path(os.path.abspath(log_dir)) == _root_logs(tmp_path)


# ---- log_dir and datasets_root empty, outputs_path non-empty: <outputs_path>/.log (user answer Q2) ----


def test_pipeline_log_falls_back_to_outputs_path_log_folder(tmp_path, working_dir, pipeline_logger):
    """REQ: log_to_file set, empty log_dir and datasets_root: pipeline.log in <outputs_path>/.log."""
    assert _pipeline_log_folder(_make_config(tmp_path, datasets_root="")) == _outputs_logs(tmp_path)
    assert not (working_dir / ".log").exists()


def test_replay_file_falls_back_to_outputs_path_log_folder(tmp_path, working_dir):
    """REQ: empty log_dir and datasets_root: the replay file in <outputs_path>/.log."""
    replay = Path(write_replay_config(_make_config(tmp_path, datasets_root="")))

    assert replay.parent == _outputs_logs(tmp_path)
    assert replay.is_file()
    assert not (working_dir / ".log").exists()


def test_scan_choices_file_falls_back_to_outputs_path_log_folder(tmp_path, working_dir):
    """REQ: empty log_dir and datasets_root: the scan choices file in <outputs_path>/.log."""
    config = _make_config(tmp_path, datasets_root="")

    write_answers(config, {})

    choices = Path(config.dataset.scan_choices)
    assert choices.parent == _outputs_logs(tmp_path)
    assert choices.is_file()
    assert not (working_dir / ".log").exists()


def test_streaming_logs_fall_back_to_outputs_path_log_folder(tmp_path, working_dir):
    """REQ: no --log, empty log_dir and datasets_root: worker and consumer logs in <outputs_path>/.log."""
    config = _make_config(tmp_path, datasets_root="")
    assert config.log is None

    log_dir = StreamingSettings.compute_log_dir(config, None)

    assert Path(os.path.abspath(log_dir)) == _outputs_logs(tmp_path)


# ---- log non-empty (--log DIR), log_dir, datasets_root and outputs_path empty: DIR (user decision 18:20) ----


def _log_option_config(tmp_path: Path) -> PipelineConfig:
    """A config whose only logs folder is the one its log (--log DIR) names: tmp_path/log_option."""
    config = _make_config(tmp_path, datasets_root="")
    config.outputs_path = ""
    config.log = str(tmp_path / "log_option")
    return config


# REQ-LOGDEFAULT-BDRABCZUK-3212633CBF2E
def test_replay_file_falls_back_to_log_option_folder(tmp_path, working_dir):
    """REQ: a non-empty log, empty log_dir, datasets_root and outputs_path: the replay file in the log folder."""
    replay = Path(write_replay_config(_log_option_config(tmp_path)))

    assert replay.parent == tmp_path / "log_option"
    assert replay.is_file()
    assert not (working_dir / ".log").exists()


# REQ-LOGDEFAULT-BDRABCZUK-41B77D0FCE6E
def test_pipeline_log_falls_back_to_log_option_folder(tmp_path, working_dir, pipeline_logger):
    """REQ: log_to_file set, a non-empty log, empty log_dir, datasets_root and outputs_path: pipeline.log there."""
    assert _pipeline_log_folder(_log_option_config(tmp_path)) == tmp_path / "log_option"
    assert not (working_dir / ".log").exists()


# REQ-LOGDEFAULT-BDRABCZUK-2700F7C408EF
def test_scan_choices_file_falls_back_to_log_option_folder(tmp_path, working_dir):
    """REQ: a non-empty log, empty log_dir, datasets_root and outputs_path: the scan choices file in the log folder."""
    config = _log_option_config(tmp_path)

    write_answers(config, {})

    choices = Path(config.dataset.scan_choices)
    assert choices.parent == tmp_path / "log_option"
    assert choices.is_file()
    assert not (working_dir / ".log").exists()


# ---- log_dir non-empty: log_dir ----


def test_explicit_log_dir_overrides_default_folder(tmp_path, working_dir, pipeline_logger):
    """REQ: a non-empty log_dir: pipeline.log, the replay file, the scan choices file and streaming logs go there."""
    explicit = tmp_path / "explicit_logs"
    config = _make_config(tmp_path, log_dir=str(explicit))

    assert _pipeline_log_folder(config) == explicit
    assert Path(write_replay_config(config)).parent == explicit
    write_answers(config, {})
    assert Path(config.dataset.scan_choices).parent == explicit
    assert Path(StreamingSettings.compute_log_dir(config, None)) == explicit
    assert not (working_dir / ".log").exists()


def test_scan_choices_file_follows_a_redirect_of_logs_folder(tmp_path, working_dir, monkeypatch):
    """A patch of replay_config.logs_folder (the conftest redirect) also moves the scan choices file: no ./.log left."""
    redirected = tmp_path / "redirected_logs"
    monkeypatch.setattr(replay_config, "logs_folder", lambda config: redirected)
    config = _make_config(tmp_path)

    write_answers(config, {})

    assert Path(config.dataset.scan_choices).parent == redirected
    assert not (working_dir / ".log").exists()
