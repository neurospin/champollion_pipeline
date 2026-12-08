"""main.py --auto hands the option to stage 6, which picks the model id folder itself (the folders exist only after
stage 5, so main.py cannot pick them).

Task TASK-AUTO-BDRABCZUK-FE2B960A6612 (epic TASK-AUTO-BDRABCZUK-B262DBBB83BD). Requirement: one per test below.
Harness: tests/main_input_autodetect_harness.py; the stage 6 script is a mock recording its command line.
"""

from unittest.mock import patch

import pytest

from tests.main_input_autodetect_harness import _batch, _exit_status, _main_module_under_test, _stop_config
from tests.main_stage_helpers import fake_script, make_morphologist_input

pytestmark = pytest.mark.unit  # noqa: V107

AUTO_OPTION = "--auto"
STAGE6 = "generate_snapshots"
SNAPSHOTS_SCRIPT = "champollion_pipeline.generate_snapshots.GenerateSnapshots"


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _stage6_argv(main_module, monkeypatch, tmp_path, *args: str) -> list[str]:
    """Run main() with stage 6 only and its script mocked; return the stage 6 command line."""
    _batch(monkeypatch)
    config = _stop_config(main_module, tmp_path, make_morphologist_input(tmp_path))
    embeddings = tmp_path / "embeddings"  # stage 6 validation needs an existing embeddings folder
    embeddings.mkdir()
    config.dataset.embeddings_path = str(embeddings)  # noqa: V101
    argv: dict[str, list[str]] = {}
    with patch(SNAPSHOTS_SCRIPT, fake_script(argv, STAGE6)):
        status = _exit_status(main_module, monkeypatch, config, "--stages", STAGE6, *args)
    assert STAGE6 in argv, f"stage 6 did not run (exit status {status})"
    return argv[STAGE6]


def test_auto_stage6_command_line_holds_auto(main_module, monkeypatch, tmp_path):
    """main.py --auto: the stage 6 command line holds --auto (REQ-AUTO-BDRABCZUK-58C05C5B2514)."""
    argv = _stage6_argv(main_module, monkeypatch, tmp_path, AUTO_OPTION)
    assert AUTO_OPTION in argv, argv
