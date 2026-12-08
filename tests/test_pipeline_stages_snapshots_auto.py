"""main.py --auto hands the option to stage 6, which picks the model id folder itself (the folders exist only after
stage 5, so main.py cannot pick them).

Task TASK-AUTO-BDRABCZUK-FE2B960A6612 (epic TASK-AUTO-BDRABCZUK-B262DBBB83BD). Requirement: one per test below.
Harness: tests/main_input_autodetect_harness.py; the stage 6 script is a mock recording its command line.
"""

import pytest

from tests import main_input_autodetect_harness
from tests.main_stage_helpers import mocked_stage_argv

pytestmark = pytest.mark.unit  # noqa: V107

AUTO_OPTION = "--auto"
STAGE6 = "generate_snapshots"
SNAPSHOTS_SCRIPT = "champollion_pipeline.generate_snapshots.GenerateSnapshots"


def _existing_embeddings(config, tmp_path) -> None:
    embeddings = tmp_path / "embeddings"  # stage 6 validation needs an existing embeddings folder
    embeddings.mkdir()
    config.dataset.embeddings_path = str(embeddings)  # noqa: V101


def _stage6_argv(monkeypatch, tmp_path, *args: str) -> list[str]:
    """Run main() with stage 6 only and its script mocked; return the stage 6 command line."""
    return mocked_stage_argv(
        main_input_autodetect_harness,
        monkeypatch,
        tmp_path,
        (STAGE6, SNAPSHOTS_SCRIPT),
        *args,
        configure=_existing_embeddings,
    )


def test_auto_stage6_command_line_holds_auto(monkeypatch, tmp_path):
    """main.py --auto: the stage 6 command line holds --auto (REQ-AUTO-BDRABCZUK-58C05C5B2514)."""
    argv = _stage6_argv(monkeypatch, tmp_path, AUTO_OPTION)
    assert AUTO_OPTION in argv, argv
