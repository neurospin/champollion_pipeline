"""Stage 4 logs the Hugging Face model fetch ERROR only when the fetch failed; a PARTIAL stage 4 names its cause.

DEF-EMBSKIP-BDRABCZUK-7B29687E7A61, symptom (b): on the rosette run jeff_test_run the model set was fetched, the
output QC excluded subjects for missing rows, and GenerateEmbeddingsStage still logged "Stage 4 could not obtain the
model set from Hugging Face ... pass --models-path", because the message fired on any non-zero status of the script.

Each test runs GenerateEmbeddingsStage.execute() with the real GenerateEmbeddings script; only the model fetch
(models/fetch.py fetch_model_set, as imported by generate_embeddings) and the steps after it that need data on disk
are replaced, so the tests do not depend on how the script tells the stage that the fetch failed.
"""

import logging
import re
from os.path import join
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from champollion_pipeline import generate_embeddings as embeddings_script
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.generate_embeddings import GenerateEmbeddings
from champollion_pipeline.models.embeddings_qc import OUTPUT_QC_FILENAME
from champollion_pipeline.pipeline_stages import GenerateEmbeddingsStage
from tests.models_source_helpers import cli_config as _cli_config
from tests.test_models_source_resolver import HF_REPO, MASKS, refuse_hub

pytestmark = pytest.mark.unit  # noqa: V107

STAGE_LOGGER = "champollion_pipeline.test_pipeline_stages_models_fetch_error"
FAILED_STATUS = 1
PARTIAL_STATUS = 3


@pytest.fixture(autouse=True)  # noqa: V103
def _no_network(monkeypatch):
    """No Hugging Face hub call reaches the network in this module."""
    refuse_hub(monkeypatch)


@pytest.fixture(autouse=True)  # noqa: V103
def _stub_stage4_output_qc():
    """Run the real output QC: overrides the conftest fixture of the same name (tests stub it where they need to)."""


def _stage(config: PipelineConfig) -> GenerateEmbeddingsStage:
    stage = GenerateEmbeddingsStage("generate_embeddings", config, logging.getLogger(STAGE_LOGGER))
    assert stage.build_args()[0] == HF_REPO, "precondition: the Hugging Face fallback is the models source"
    return stage


def _refuse_fetch(*_args, **_kwargs):
    """fetch_model_set when no strategy obtains the model set: Hugging Face is unreachable."""
    raise RuntimeError("Failed to download from Hugging Face: offline")


def _fetched(tmp_path: Path):
    """A fetch_model_set that obtains the model set in tmp_path/fetched, as on jeff_test_run."""
    fetched = tmp_path / "fetched"
    fetched.mkdir(exist_ok=True)
    return MagicMock(return_value=(str(fetched), {"type": "huggingface", "repo_id": HF_REPO, "subfolder": MASKS}))


def _stub_steps_after_fetch(monkeypatch, tmp_path: Path) -> None:
    """Fetch succeeds; the region refusal, evaluate.py and the provenance file need no data on disk."""
    monkeypatch.setattr(embeddings_script, "fetch_model_set", _fetched(tmp_path))
    monkeypatch.setattr(embeddings_script, "refuse_unmapped_regions", MagicMock(return_value=None))
    monkeypatch.setattr(GenerateEmbeddings, "_build_provenance", MagicMock(return_value={}))
    monkeypatch.setattr(GenerateEmbeddings, "_write_provenance", MagicMock(return_value=""))
    monkeypatch.setattr(GenerateEmbeddings, "_run_per_region", MagicMock(return_value=0))
    monkeypatch.setattr(GenerateEmbeddings, "_remove_excluded_rows", MagicMock(return_value=None))


def _models_path_errors(pipeline_caplog) -> list[str]:
    errors = [r.getMessage() for r in pipeline_caplog.records if r.levelno >= logging.ERROR]
    return [m for m in errors if "--models-path" in m]


class TestFetchFailure:
    """REQ-MODELSRC-BDRABCZUK-164640EADD09 (supersedes REQ-MODELSRC-BDRABCZUK-2F35B98A4C14)."""

    def test_failed_fetch_logs_one_models_path_error(self, tmp_path, pipeline_caplog, monkeypatch):
        config = _cli_config(tmp_path)
        stage = _stage(config)
        monkeypatch.setattr(embeddings_script, "fetch_model_set", _refuse_fetch)

        result = stage.execute()

        assert not result.success, f"stage 4 succeeded with no model set: {result!r}"
        cache = config.dataset.models_cache
        naming = [m for m in _models_path_errors(pipeline_caplog) if cache in m]
        assert len(naming) == 1, (
            f"expected one ERROR naming --models-path and {cache}; --models-path ERRORs: "
            f"{_models_path_errors(pipeline_caplog)!r}"
        )

    def test_keyboard_interrupt_during_fetch_propagates(self, tmp_path, pipeline_caplog, monkeypatch):
        stage = _stage(_cli_config(tmp_path))

        def _interrupt(*_args, **_kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(embeddings_script, "fetch_model_set", _interrupt)

        with pytest.raises(KeyboardInterrupt):
            stage.execute()
        assert _models_path_errors(pipeline_caplog) == [], (
            f"a KeyboardInterrupt is not a failed fetch; --models-path ERRORs: {_models_path_errors(pipeline_caplog)!r}"
        )


class TestFetchedModelSet:
    """REQ-EMBSKIP-BDRABCZUK-8AE060F54734."""

    @pytest.mark.parametrize(
        "statuses",
        [
            pytest.param((FAILED_STATUS, 0, FAILED_STATUS), id="input-qc-failed"),
            pytest.param((0, PARTIAL_STATUS, PARTIAL_STATUS), id="output-qc-partial"),
        ],
    )
    def test_no_models_path_error_after_fetch(self, tmp_path, pipeline_caplog, monkeypatch, statuses):
        """jeff_test_run: the model set was fetched, then a QC status, not the fetch, made the status non-zero.

        ``statuses``: the input QC status, the output QC status, the stage 4 status they give.
        """
        input_status, output_status, expected = statuses
        stage = _stage(_cli_config(tmp_path))
        _stub_steps_after_fetch(monkeypatch, tmp_path)
        monkeypatch.setattr(GenerateEmbeddings, "_run_input_qc", MagicMock(return_value=input_status))
        monkeypatch.setattr(GenerateEmbeddings, "_run_output_qc", MagicMock(return_value=output_status))

        result = stage.execute()

        assert result.return_code == expected, f"precondition: stage 4 status {result.return_code}, not {expected}"
        assert _models_path_errors(pipeline_caplog) == [], "a fetched model set logged the --models-path ERROR"


class TestPartialCause:
    """REQ-EMBSKIP-BDRABCZUK-A4B77AF52C50."""

    def test_partial_warning_names_output_qc_count_and_path(self, tmp_path, pipeline_caplog, monkeypatch):
        """Two subjects lack their rows in full_embeddings.csv: the PARTIAL WARNING names 2 and output_qc.tsv."""
        stage = _stage(_cli_config(tmp_path))
        output_base = stage.output_dir()
        Path(output_base).mkdir(parents=True, exist_ok=True)
        _stub_steps_after_fetch(monkeypatch, tmp_path)
        monkeypatch.setattr(GenerateEmbeddings, "_run_input_qc", MagicMock(return_value=0))
        run = SimpleNamespace(entries=[], compute_output_folders=lambda _base: {})
        monkeypatch.setattr(GenerateEmbeddings, "_get_run", MagicMock(return_value=run))
        monkeypatch.setattr(embeddings_script, "write_model_widths", MagicMock(return_value=None))
        monkeypatch.setattr(embeddings_script, "read_qc_tsv", MagicMock(return_value=[]))
        rows = [
            {"participant_id": "sub-01", "qc": 0, "reason": "missing_row"},
            {"participant_id": "sub-02", "qc": 0, "reason": "missing_row"},
            {"participant_id": "sub-03", "qc": 1, "reason": ""},
        ]
        monkeypatch.setattr(embeddings_script, "fetch_named_files_qc_rows", MagicMock(return_value=rows))

        result = stage.execute()

        assert result.partial, f"precondition: stage 4 not PARTIAL: {result!r}"
        qc_path = join(output_base, OUTPUT_QC_FILENAME)
        partial = [
            r.getMessage()
            for r in pipeline_caplog.records
            if r.levelno == logging.WARNING and "PARTIAL" in r.getMessage()
        ]
        # The count is looked for outside the path: a pytest tmp path can hold a "2" of its own.
        naming = [m for m in partial if qc_path in m and re.search(r"\b2\b", m.replace(qc_path, ""))]
        assert len(naming) == 1, f"expected one PARTIAL WARNING naming 2 excluded subjects and {qc_path}; {partial!r}"
