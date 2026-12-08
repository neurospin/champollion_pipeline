"""main.py --auto hands the option to stage 4, which answers its own local copy prompt (the models source is
fetched inside the stage 4 script, so main.py cannot answer it).

Task TASK-AUTO-BDRABCZUK-6393BD9C177B (epic TASK-AUTO-BDRABCZUK-8A14E5C48CF2). Requirement: one per test below.
Harness: tests/main_input_autodetect_harness.py; the stage 4 script is a mock recording its command line.
"""

import pytest

from tests import main_input_autodetect_harness
from tests.main_stage_helpers import mocked_stage_argv

pytestmark = pytest.mark.unit  # noqa: V107

AUTO_OPTION = "--auto"
STAGE4 = "generate_embeddings"
EMBEDDINGS_SCRIPT = "champollion_pipeline.generate_embeddings.GenerateEmbeddings"


def _no_models_path(config, _tmp_path) -> None:
    config.models_path = ""  # noqa: V101 - no models path: the stage 4 models source cascade ends at Hugging Face


def _stage4_argv(monkeypatch, tmp_path, *args: str) -> list[str]:
    """Run main() with stage 4 only and its script mocked; return the stage 4 command line."""
    return mocked_stage_argv(
        main_input_autodetect_harness,
        monkeypatch,
        tmp_path,
        (STAGE4, EMBEDDINGS_SCRIPT),
        *args,
        configure=_no_models_path,
    )


def test_auto_stage4_command_line_holds_auto(monkeypatch, tmp_path):
    """main.py --auto: the stage 4 command line holds --auto (REQ-AUTO-BDRABCZUK-EA171A4DE452)."""
    argv = _stage4_argv(monkeypatch, tmp_path, AUTO_OPTION)
    assert AUTO_OPTION in argv, argv
