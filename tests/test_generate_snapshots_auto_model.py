"""generate_snapshots --auto: with two or more model id folders and no --model, the UMAP step renders the first model
id folder in sorted order and logs the pick in one INFO record.

Task TASK-AUTO-BDRABCZUK-FE2B960A6612 (epic TASK-AUTO-BDRABCZUK-B262DBBB83BD); user rule 2026-11-30: --auto picks the
first sorted candidate and logs the pick. Without --auto the several-folders refusal stays (pinned by
tests/test_generate_snapshots_multi_model.py). Requirements: one per test below.
The stage 5 layout is built by hand (synthetic embeddings, made-up subject ids); the UMAP renderer is a mock.
"""

import logging
from pathlib import Path

import pytest

from champollion_pipeline.generate_snapshots import GenerateSnapshots
from tests.test_generate_snapshots_multi_model import _id_folder, _reference, _rendered_dir, _run, _umap_args

pytestmark = pytest.mark.unit  # noqa: V107

AUTO_OPTION = "--auto"
# Model ids written out of sorted order; sorted, "grp/run1" comes first.
MODEL_IDS = ("run_b", "run_a", "grp/run1")
FIRST_MODEL_ID = "grp/run1"


def _assert_auto_option_known(root: Path) -> None:
    """Fail the test when the generate_snapshots parser does not accept --auto."""
    try:
        GenerateSnapshots().parse_args(["--output_dir", str(root / "probe"), AUTO_OPTION])
    except SystemExit as exc:
        pytest.fail(f"generate_snapshots rejects the --auto option (SystemExit {exc.code})")


def _three_model_ids(root: Path) -> Path:
    """Embeddings folder holding the three MODEL_IDS folders; return it."""
    embeddings = root / "embeddings"
    for model_id in MODEL_IDS:
        _id_folder(embeddings, model_id)
    return embeddings


def test_auto_renders_first_model_id_folder(tmp_path):
    """--auto, no --model, three model id folders: the UMAP step renders the first id folder in sorted order
    (REQ-AUTO-BDRABCZUK-FF5DCDE17061)."""
    _assert_auto_option_known(tmp_path)
    embeddings = _three_model_ids(tmp_path)
    status, render = _run([*_umap_args(tmp_path, embeddings, _reference(tmp_path)), AUTO_OPTION])
    assert render.called, f"no UMAP render (exit status {status})"
    assert Path(_rendered_dir(render)) == embeddings / FIRST_MODEL_ID


def test_auto_model_pick_logs_one_info_record(tmp_path, pipeline_caplog):
    """--auto picks a model id folder: one INFO record holds '--model grp/run1' and names each candidate id
    (REQ-AUTO-BDRABCZUK-BBD02A907451)."""
    _assert_auto_option_known(tmp_path)
    embeddings = _three_model_ids(tmp_path)
    _run([*_umap_args(tmp_path, embeddings, _reference(tmp_path)), AUTO_OPTION])
    infos = [record.getMessage() for record in pipeline_caplog.records if record.levelno == logging.INFO]
    picks = [message for message in infos if f"--model {FIRST_MODEL_ID}" in message]
    assert len(picks) == 1, f"{len(picks)} INFO records hold '--model {FIRST_MODEL_ID}': {infos}"
    missing = [model_id for model_id in MODEL_IDS if model_id not in picks[0]]
    assert not missing, f"the pick record does not name {missing}: {picks[0]}"
