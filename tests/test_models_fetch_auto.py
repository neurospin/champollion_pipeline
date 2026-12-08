"""generate_embeddings --auto: a models source that is not found is answered without the local copy prompt, by a
download of the --model-version subfolder of the Hugging Face fallback repository, or of the whole repository when
no --model-version is given (user decision 2026-12-08).

Task TASK-AUTO-BDRABCZUK-6393BD9C177B (epic TASK-AUTO-BDRABCZUK-8A14E5C48CF2). Requirement: one per test below.
No network: the huggingface_hub module of models/fetch.py is a mock that writes the subfolder it was asked for;
builtins.input fails the test when called.
"""

import logging
import os
from os.path import join
from unittest.mock import MagicMock, patch

import pytest

from champollion_pipeline.generate_embeddings import GenerateEmbeddings
from champollion_pipeline.models import fetch as models_fetch
from champollion_pipeline.models.fetch import HF_FALLBACK_REPO_ID
from tests.embeddings_parse_helpers import MASKS_ARGS

pytestmark = pytest.mark.unit  # noqa: V107

AUTO_OPTION = "--auto"
VERSION = "canonical_corrected_26_1"
STDIN_READ = "standard input read: --auto must not ask the local copy prompt"


def _parse_auto(tmp_path, models_source: str, version: str | None) -> GenerateEmbeddings:
    """A GenerateEmbeddings whose args are parsed by the real parser with --auto, and --model-version when version is
    given (else --masks); fail on rejection."""
    version_args = ["--model-version", version] if version else list(MASKS_ARGS)
    argv = [models_source, str(tmp_path / "TEST01"), *version_args, AUTO_OPTION]
    script = GenerateEmbeddings()
    try:
        script.parse_args(argv)
    except SystemExit as exc:
        pytest.fail(f"GenerateEmbeddings parser rejected {argv!r} (SystemExit {exc.code})")
    return script


def _hub() -> MagicMock:
    """A huggingface_hub mock whose snapshot_download writes the --model-version subfolder into local_dir."""

    def snapshot_download(**kwargs) -> str:
        os.makedirs(join(kwargs["local_dir"], VERSION), exist_ok=True)
        return kwargs["local_dir"]

    hub = MagicMock()
    hub.snapshot_download.side_effect = snapshot_download  # noqa: V101
    return hub


def _fetch_missing(tmp_path, monkeypatch, terminal: bool, version: str | None = VERSION) -> tuple[MagicMock, str, str]:
    """fetch_models on a models source that does not exist, with --auto and --model-version version (none when
    None); return the hub mock, the source, the result.

    SSL_CERT_FILE is set for the test only, so the download never writes it into the process environment.
    """
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "ca.crt"))
    missing = str(tmp_path / "no_such_models")
    script = _parse_auto(tmp_path, missing, version)
    hub = _hub()
    with (
        patch.object(models_fetch, "huggingface_hub", hub),
        patch.object(models_fetch.sys.stdin, "isatty", return_value=terminal),
        patch("builtins.input", side_effect=AssertionError(STDIN_READ)),
    ):
        fetched = script.fetch_models(missing)
    return hub, missing, fetched


@pytest.mark.parametrize("terminal", [True, False], ids=["terminal", "no-terminal"])
def test_auto_missing_models_downloaded_without_reading_stdin(tmp_path, monkeypatch, terminal):
    """--auto, models source not found: the --model-version subfolder of the Hugging Face fallback repository is
    downloaded and no standard input is read (REQ-AUTO-BDRABCZUK-33061C00C8BE)."""
    hub, _missing, fetched = _fetch_missing(tmp_path, monkeypatch, terminal)
    hub.snapshot_download.assert_called_once()
    call = hub.snapshot_download.call_args.kwargs
    assert call["repo_id"] == HF_FALLBACK_REPO_ID
    assert call["allow_patterns"] == [f"{VERSION}/*"]
    assert fetched == join(call["local_dir"], VERSION)


@pytest.mark.parametrize("terminal", [True, False], ids=["terminal", "no-terminal"])
def test_auto_missing_models_without_version_downloads_whole_repository(tmp_path, monkeypatch, terminal):
    """--auto without --model-version, models source not found: the whole Hugging Face fallback repository is
    downloaded and no standard input is read (REQ-AUTO-BDRABCZUK-B108FFB42AD0)."""
    hub, _missing, fetched = _fetch_missing(tmp_path, monkeypatch, terminal, version=None)
    hub.snapshot_download.assert_called_once()
    call = hub.snapshot_download.call_args.kwargs
    assert call["repo_id"] == HF_FALLBACK_REPO_ID
    assert call["allow_patterns"] is None
    assert fetched == call["local_dir"]


@pytest.mark.parametrize("version", [VERSION, None], ids=["model-version", "no-model-version"])
def test_auto_download_logs_one_info_record(tmp_path, monkeypatch, pipeline_caplog, version):
    """--auto download in place of the local copy prompt, with or without --model-version: one INFO record names the
    models source not found and the Hugging Face fallback repository (REQ-AUTO-BDRABCZUK-48F86683EADE)."""
    _hub_mock, missing, _fetched = _fetch_missing(tmp_path, monkeypatch, terminal=True, version=version)
    records = [
        record
        for record in pipeline_caplog.records
        if record.levelno == logging.INFO
        and missing in record.getMessage()
        and HF_FALLBACK_REPO_ID in record.getMessage()
    ]
    assert len(records) == 1, [record.getMessage() for record in pipeline_caplog.records]
