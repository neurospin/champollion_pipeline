"""When main.py makes the scan choices, and how it reads a list answer.

TASK-ARGDISC-BDRABCZUK-1975F8F58041, user decisions 2026-11-30 15:08:
- Q2 "Only with stage 2": the acquisition, session, run and analysis choices run only in batch (sequential) mode with
  run_cortical_tiles enabled, on the Morphologist subjects folder as it is before any stage; streaming mode is out of
  scope. Without stage 2 (or in streaming mode) a subject folder holding two acquisition folders neither asks nor stops.
- Q3 "Accept, but allow spaces": a list answer ignores the spaces around its commas ("ses-1, ses-10" is accepted); an
  item that is none of the listed choices still stops with exit status 1.

- REQ-ARGDISC-BDRABCZUK-C3F983249220 (prompt, supersedes 7EB49065C90A) and -F0BFE2C3686D (headless stop, supersedes
  BB6BED33018F): only in sequential mode with run_cortical_tiles enabled.
- REQ-ARGDISC-BDRABCZUK-68B26ADD9E60, -621E759AFBB5, -F58CC6A43D99 (supersede 2CF9476A0528, 640EF5FBABA3,
  29BD2DF8CE28): the BIDS session, run and analysis prompts, only in sequential mode with run_cortical_tiles enabled.
- REQ-ARGDISC-BDRABCZUK-72E772E79189: spaces around the commas of a list answer are ignored.
- REQ-INPUTKIND-BDRABCZUK-AA5D3C7E5BA1 (supersedes C15C456341F1): an item, read without its surrounding spaces, that is
  none of the listed choices stops with exit status 1.

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts or orchestrator). Trees: names
only, made-up subject ids.
"""

import pytest

from tests.acquisition_choice_fixtures import classic_tree
from tests.main_input_autodetect_harness import (
    _assert_stopped,
    _config,
    _exit_status,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _streams,
    _terminal,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture
from tests.test_main_bids_scan_choice import ENTITIES, _kept, _names, _run_bids, _tree

pytestmark = pytest.mark.unit  # noqa: V107

STAGE3 = "generate_champollion_config"
STREAMING_RUNNER = "champollion_pipeline.streaming.runner.run_parallel_pipeline"
TWO_ACQUISITIONS = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV1")}
TTYS = pytest.mark.parametrize("ttys", [(True, True), (False, True)], ids=["terminal", "headless"])


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _recording_orchestrator(main_module, monkeypatch) -> list:
    """Replace PipelineOrchestrator; return the list each configuration it is built with is appended to."""
    seen = []

    class RecordingOrchestrator:
        def __init__(self, run_config) -> None:
            seen.append(run_config)

        def run(self) -> int:
            return 0

    monkeypatch.setattr(main_module, "PipelineOrchestrator", RecordingOrchestrator)
    return seen


# ====================== Q2: only in sequential mode with run_cortical_tiles enabled ======================


@TTYS
def test_no_acquisition_choice_without_stage2(main_module, monkeypatch, tmp_path, ttys):
    """--stages generate_champollion_config on two acquisition folders per subject: no answer read, the run goes on."""
    terminal = _streams(monkeypatch, *ttys)
    seen = _recording_orchestrator(main_module, monkeypatch)
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "s", TWO_ACQUISITIONS))
    status = _exit_status(main_module, monkeypatch, config, "--stages", STAGE3)
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} answers read without run_cortical_tiles"
    assert status == 0, f"main() exit status {status} without run_cortical_tiles"
    assert len(seen) == 1, "the pipeline did not run without run_cortical_tiles"


@TTYS
def test_no_acquisition_choice_in_streaming_mode(main_module, monkeypatch, tmp_path, ttys):
    """--mode streaming on two acquisition folders per subject: no answer read, the streaming runner runs."""
    terminal = _streams(monkeypatch, *ttys)
    calls = []
    monkeypatch.setattr(STREAMING_RUNNER, lambda *args, **_kwargs: calls.append(args) or 0)
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "s", TWO_ACQUISITIONS))
    config.dataset.embeddings_only = True
    status = _exit_status(main_module, monkeypatch, config, "--mode", "streaming")
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} answers read in streaming mode"
    assert status == 0, f"main() exit status {status} in streaming mode"
    assert len(calls) == 1, "the streaming runner did not run"


@pytest.mark.parametrize("entity", list(ENTITIES))
def test_no_bids_prompt_without_stage2(main_module, monkeypatch, tmp_path, entity):
    """BIDS mode, two ses- (run-, ana-) folders per subject folder, --stages generate_champollion_config: no prompt."""
    terminal = _terminal(monkeypatch)
    seen = _recording_orchestrator(main_module, monkeypatch)
    config = _config(main_module, tmp_path, _tree(tmp_path, entity, _names(entity, 1, 2)))
    config.dataset.bids = True
    config.dataset.path_to_graph = None
    status = _exit_status(main_module, monkeypatch, config, "--stages", STAGE3)
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} answers read without run_cortical_tiles"
    assert status == 0, f"main() exit status {status} without run_cortical_tiles"
    assert len(seen) == 1, "the pipeline did not run without run_cortical_tiles"


# ====================== Q3: spaces around the commas of a list answer ======================


@pytest.mark.parametrize("entity", list(ENTITIES))
def test_list_answer_spaces_around_commas_are_ignored(main_module, monkeypatch, tmp_path, entity):
    """X-1, X-2 and X-10 listed: the answer 'X-1, X-10' (the user's example form) keeps X-1 and X-10 in stage 2."""
    one, ten = _names(entity, 1, 10)
    subjects = _tree(tmp_path, entity, _names(entity, 1, 2, 10))
    terminal, status, argv = _run_bids(main_module, monkeypatch, tmp_path, subjects, f"{one}, {ten}")
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} answers read for three {entity} folders per subject"
    assert "run_cortical_tiles" in argv, f"stage 2 did not run after the answer '{one}, {ten}' (exit status {status})"
    kept = _kept(argv, tmp_path, subjects, entity)
    assert kept == {(subject, name) for subject in ("sub-01", "sub-02") for name in (one, ten)}, f"kept {sorted(kept)}"


def test_list_answer_with_unlisted_item_exit_1(main_module, monkeypatch, tmp_path):
    """ses-1 and ses-2 listed: the answer 'ses-1, ses-9' names ses-9, which is not listed: exit status 1, no stage."""
    terminal = _terminal(monkeypatch, "ses-1, ses-9")
    config = _stop_config(main_module, tmp_path, _tree(tmp_path, "session", _names("session", 1, 2)))
    config.dataset.bids = True
    config.dataset.path_to_graph = None
    status, argv = _run_stages(main_module, monkeypatch, config)
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} answers read: the session prompt did not ask"
    _assert_stopped(status, argv)
