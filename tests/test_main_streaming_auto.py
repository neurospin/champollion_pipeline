"""main.py --mode streaming --auto: a models source that is not found is answered without the local copy prompt, by a
download of the whole Hugging Face fallback repository, and the run goes on with the downloaded model set (user
decision 2026-12-08).

Task TASK-AUTO-BDRABCZUK-5793CFB7F25D (epic TASK-AUTO-BDRABCZUK-B262DBBB83BD). The streaming runner fetches the
models in process, so the stage 4 --auto of TASK-AUTO-BDRABCZUK-6393BD9C177B does not reach it. Requirements:
    test_streaming_auto_missing_models_downloads_whole_repository (REQ-AUTO-BDRABCZUK-26014FE8998B)
    test_streaming_auto_download_logs_one_info_record (REQ-AUTO-BDRABCZUK-EE62ECA01B4C)
    test_streaming_auto_run_embeds_with_downloaded_models (REQ-AUTO-BDRABCZUK-72A8CD6B1C45)

main() runs with the real run_parallel_pipeline and the real fetch_model_set. Stubbed: the update check and the process
setup, the scan listing (one scan), the producer and consumer pools (_run_streaming records the models path it is
handed) and the huggingface_hub module (a mock writing nothing but the local folder). No network; builtins.input
fails the test when called.
"""

import logging
import os
from unittest.mock import MagicMock, patch

import pytest

import champollion_pipeline.streaming.runner as streaming_runner
from champollion_pipeline.file_indexer import ScanId
from champollion_pipeline.models import fetch as models_fetch
from champollion_pipeline.models.fetch import HF_FALLBACK_REPO_ID
from champollion_pipeline.run_status import RunStatusFile
from tests.main_stage_helpers import enter_work_dir, load_main_module, stub_main_setup

pytestmark = pytest.mark.unit  # noqa: V107

MAIN = load_main_module("_champollion_main_streaming_auto_under_test")

STREAMING_AUTO_ARGS = ("--mode", "streaming", "--auto")
STDIN_READ = "standard input read: --auto must not ask the local copy prompt"
TERMINAL_IDS = ["terminal", "no-terminal"]


def _hub() -> MagicMock:
    """A huggingface_hub mock whose snapshot_download creates local_dir and returns it."""

    def snapshot_download(**kwargs) -> str:
        os.makedirs(kwargs["local_dir"], exist_ok=True)
        return kwargs["local_dir"]

    hub = MagicMock()
    hub.snapshot_download.side_effect = snapshot_download  # noqa: V101
    return hub


def _streaming_config(tmp_path, missing_models: str):
    """Embeddings-only streaming PipelineConfig under tmp_path whose models_path does not exist, Hugging Face off."""
    config = MAIN.PipelineConfig(
        root_path=str(tmp_path),
        data_path=str(tmp_path / "data"),
        models_path=missing_models,
        outputs_path=str(tmp_path / "outputs"),
    )
    config.mode = "streaming"
    dataset = config.dataset
    dataset.morphologist_graphs = str(tmp_path / "graphs")  # noqa: V101
    dataset.cortical_tiles_output = str(tmp_path / "tiles")  # noqa: V101
    dataset.crops_path = str(tmp_path / "tiles" / "crops")  # noqa: V101
    dataset.datasets_root = str(tmp_path / "data" / "DS")  # noqa: V101
    dataset.models_cache = str(tmp_path / "models_cache")  # noqa: V101
    dataset.embeddings_only = True
    dataset.hf_enabled = False  # noqa: V101
    config.log_to_file = False  # noqa: V101
    return config


@pytest.fixture
def streaming_auto_run(monkeypatch, tmp_path):
    """Run main() --mode streaming --auto on a models source that does not exist.

    Returns a callable (terminal) -> (exit code, hub mock, missing source, models paths handed to the streaming run).
    """
    enter_work_dir(monkeypatch, tmp_path)
    stub_main_setup(MAIN, monkeypatch)
    monkeypatch.setattr(MAIN, "start_profiling", lambda *a, **k: None)
    monkeypatch.setattr("champollion_utils.script_builder.start_profiling", lambda *a, **k: None)
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "ca.crt"))
    missing = str(tmp_path / "no_such_models")
    config = _streaming_config(tmp_path, missing)
    monkeypatch.setattr(MAIN, "create_default_config", lambda: config)
    original_open = RunStatusFile.open
    monkeypatch.setattr(
        RunStatusFile, "open", lambda self, _outputs_path, names: original_open(self, tmp_path / "outputs", names)
    )
    monkeypatch.setattr(streaming_runner, "_list_scans", lambda *_a: [ScanId("sub-01", "default_acquisition")])
    handed: list[str] = []

    def _record_run(_state, models_path: str) -> int:
        handed.append(models_path)
        return 0

    monkeypatch.setattr(streaming_runner, "_run_streaming", _record_run)

    def _run(terminal: bool):
        hub = _hub()
        monkeypatch.setattr("sys.argv", ["main.py", *STREAMING_AUTO_ARGS])
        with (
            patch.object(models_fetch, "huggingface_hub", hub),
            patch.object(models_fetch.sys.stdin, "isatty", return_value=terminal),
            patch("builtins.input", side_effect=AssertionError(STDIN_READ)),
        ):
            code = MAIN.main()
        return code, hub, missing, handed

    return _run


@pytest.mark.parametrize("terminal", [True, False], ids=TERMINAL_IDS)
def test_streaming_auto_missing_models_downloads_whole_repository(streaming_auto_run, terminal):
    """--mode streaming --auto, models source not found: the whole Hugging Face fallback repository is downloaded and
    no standard input is read (REQ-AUTO-BDRABCZUK-26014FE8998B)."""
    _code, hub, _missing, _handed = streaming_auto_run(terminal)

    hub.snapshot_download.assert_called_once()
    call = hub.snapshot_download.call_args.kwargs
    assert call["repo_id"] == HF_FALLBACK_REPO_ID
    assert call["allow_patterns"] is None


def test_streaming_auto_download_logs_one_info_record(streaming_auto_run, pipeline_caplog):
    """--mode streaming --auto download in place of the local copy prompt: one INFO record names the models source not
    found and the Hugging Face fallback repository (REQ-AUTO-BDRABCZUK-EE62ECA01B4C)."""
    _code, _hub_mock, missing, _handed = streaming_auto_run(True)

    records = [
        record
        for record in pipeline_caplog.records
        if record.levelno == logging.INFO
        and missing in record.getMessage()
        and HF_FALLBACK_REPO_ID in record.getMessage()
    ]
    assert len(records) == 1, [record.getMessage() for record in pipeline_caplog.records]


@pytest.mark.parametrize("terminal", [True, False], ids=TERMINAL_IDS)
def test_streaming_auto_run_embeds_with_downloaded_models(streaming_auto_run, terminal):
    """--mode streaming --auto, models source not found: the streaming run (producers and consumer) is handed the model
    set downloaded from the Hugging Face fallback repository and the run ends with 0
    (REQ-AUTO-BDRABCZUK-72A8CD6B1C45)."""
    code, hub, _missing, handed = streaming_auto_run(terminal)

    downloaded = [call.kwargs["local_dir"] for call in hub.snapshot_download.call_args_list]
    assert len(downloaded) == 1, f"expected one download, got {downloaded}"
    assert handed == downloaded
    assert code == 0
