"""Default folder of main.py's own log files: ./.log in the working directory, unless log_dir names another folder.

pipeline.log, the replay file, the scan choices file and the streaming worker and consumer logs go to the .log folder
of the current working directory (the folder of main.py's run log ./.log/champollion_pipeline_<stamp>.log) when
log_dir is empty; a non-empty log_dir still wins (TASK-EMBSKIP-BDRABCZUK-900432676EA3, user decision 2026-12-08).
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


def _make_config(tmp_path: Path, log_dir: str = "") -> PipelineConfig:
    """A config with file logging on, no console logging, an outputs folder outside the working directory."""
    return PipelineConfig(
        outputs_path=str(tmp_path / "outputs"), log_dir=log_dir, log_to_file=True, log_to_console=False
    )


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


def test_pipeline_log_defaults_to_working_directory_log_folder(tmp_path, working_dir, pipeline_logger):
    """REQ: log_to_file set and an empty log_dir: pipeline.log is written in ./.log."""
    assert _pipeline_log_folder(_make_config(tmp_path)) == working_dir / ".log"


def test_replay_file_defaults_to_working_directory_log_folder(tmp_path, working_dir):
    """REQ: an empty log_dir: the replay file is written in ./.log."""
    replay = Path(write_replay_config(_make_config(tmp_path)))

    assert replay.parent == working_dir / ".log"
    assert replay.is_file()


def test_scan_choices_file_defaults_to_working_directory_log_folder(tmp_path, working_dir):
    """REQ: an empty log_dir: the scan choices file is written in ./.log."""
    config = _make_config(tmp_path)

    write_answers(config, {})

    choices = Path(config.dataset.scan_choices)
    assert choices.parent == working_dir / ".log"
    assert choices.is_file()


def test_streaming_logs_default_to_working_directory_log_folder(tmp_path, working_dir):
    """REQ: a streaming run with no --log and an empty log_dir: worker and consumer logs go to ./.log."""
    config = _make_config(tmp_path)
    assert config.log is None

    log_dir = StreamingSettings.compute_log_dir(config, None)

    assert Path(os.path.abspath(log_dir)) == working_dir / ".log"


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
