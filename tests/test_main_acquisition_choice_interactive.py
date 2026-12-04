"""main.py on a terminal on subject folders holding more than one t1mri acquisition folder (interactive choice).

TASK-ARGDISC-BDRABCZUK-1975F8F58041 (user decision 2026-11-30 12:15; user rule 13:35 "If there are choices make them
interractive", REQ-ARGDISC-BDRABCZUK-71E60394075A). The acquisition prompt mirrors the subjects folder prompt. User
decision 2026-11-30 15:08 ("One prompt per subject"): each subject folder left with more than one acquisition folder
gets its own prompt, listing that subject folder's acquisition folders; the answers reach stage 2 per subject folder
(tests/test_main_acquisition_per_subject.py).

- REQ-ARGDISC-BDRABCZUK-C3F983249220 (supersedes 7EB49065C90A): with dataset.session empty, a prompt per subject
  folder, naming it; the prompt lists its acquisition folder names (REQ-ARGDISC-BDRABCZUK-DADA0ADF7D25).
- REQ-ARGDISC-BDRABCZUK-3CE33744E27D: in natural order (3TV2 before 3TV10).
- REQ-ARGDISC-BDRABCZUK-5FAB0588BA2C (supersedes 098E04AE018F, user decision 2026-11-30 14:22 "Keep * for BIDS
  only"): in BIDS mode the session prompt answer * keeps the graphs of each listed ses- folder in stage 2. On a classic
  tree * keeps each listed acquisition folder since TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F
  (REQ-ARGDISC-BDRABCZUK-E14D5B1203FD, tests/test_main_acquisition_several_per_subject.py).
- REQ-INPUTKIND-BDRABCZUK-AA5D3C7E5BA1 (supersedes C15C456341F1): an unlisted answer stops with exit status 1 (any
  prompt; items are read without the spaces around them).
- REQ-INPUTKIND-BDRABCZUK-36999DA2A2A8: end of input at the prompt stops with exit status 1 (reused, any prompt).

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only.
"""

import re

import pytest

from tests.acquisition_choice_fixtures import (
    ANSWER_EVERY,
    SESSION_OPTION,
    bids_tree,
    classic_tree,
    graph_folders,
    stage2_graphs_map,
)
from tests.main_input_autodetect_harness import (
    STAGE2,
    _assert_stopped,
    _config,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _terminal,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

TWO_ACQUISITIONS = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV1")}
ONE_ACQUISITION_EACH = {"aa01": ("3TV0",), "aa02": ("3TV1",)}
TWO_SESSIONS = {subject: (("ses-1", "run-0", "ana-0"), ("ses-2", "run-0", "ana-0")) for subject in ("sub-01", "sub-02")}
SESSION_DEPTH = 1  # <subject>/<ses>/<run>/<ana>


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def test_acquisition_prompt_lists_each_acquisition(main_module, monkeypatch, tmp_path):
    """Two acquisition folders per subject on a terminal: one answer read, after a prompt naming 3TV0 and 3TV1."""
    terminal = _terminal(monkeypatch, "3TV1")
    _run_stages(
        main_module, monkeypatch, _config(main_module, tmp_path, classic_tree(tmp_path / "s", TWO_ACQUISITIONS))
    )
    assert terminal.stdin.reads, "no answer was read on a terminal for two acquisition folders per subject"
    for name in ("3TV0", "3TV1"):
        assert name in terminal.written(), f"prompt lacks {name!r}: {terminal.written()!r}"


def test_given_session_asks_nothing(main_module, monkeypatch, tmp_path):
    """--session 3TV1 on a terminal: no answer read, stage 2 runs."""
    terminal = _terminal(monkeypatch)
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "s", TWO_ACQUISITIONS))
    status, argv = _run_stages(main_module, monkeypatch, config, SESSION_OPTION, "3TV1")
    assert terminal.stdin.reads == 0, "an answer was read although --session was given"
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"


def test_one_acquisition_per_subject_asks_nothing(main_module, monkeypatch, tmp_path):
    """One acquisition folder per subject folder on a terminal: no answer read, stage 2 runs."""
    terminal = _terminal(monkeypatch)
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "s", ONE_ACQUISITION_EACH))
    status, argv = _run_stages(main_module, monkeypatch, config)
    assert terminal.stdin.reads == 0, "an answer was read with one acquisition folder per subject"
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"


def test_acquisition_prompt_lists_in_natural_order(main_module, monkeypatch, tmp_path):
    """3TV2 comes before 3TV10 in the prompt (runs of digits compared as numbers)."""
    terminal = _terminal(monkeypatch, "3TV2")
    tree = classic_tree(tmp_path / "s", {"aa01": ("3TV10", "3TV2")})
    _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, tree))
    written = terminal.written()
    second, tenth = re.search(r"\b3TV2\b", written), re.search(r"\b3TV10\b", written)
    assert second and tenth, f"prompt lacks 3TV2 or 3TV10: {written!r}"
    assert second.start() < tenth.start(), f"3TV10 is listed before 3TV2: {written!r}"


def test_answer_all_feeds_stage2_session(main_module, monkeypatch, tmp_path):
    """BIDS mode, sub-01 and sub-02 each with ses-1 and ses-2: one answer * keeps every listed session in stage 2."""
    terminal = _terminal(monkeypatch, ANSWER_EVERY)
    subjects = bids_tree(tmp_path / "s", TWO_SESSIONS)
    config = _config(main_module, tmp_path, subjects)
    config.dataset.bids = True
    config.dataset.path_to_graph = None  # graph discovery: the default names the classic t1mri graph folder
    status, argv = _run_stages(main_module, monkeypatch, config)
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} answers read for two sessions per subject folder"
    assert STAGE2 in argv, f"stage 2 did not run after the answer * (exit status {status})"
    kept = graph_folders(stage2_graphs_map(argv[STAGE2], tmp_path / "stage2"), subjects, SESSION_DEPTH)
    expected = {(subject, scan[0]) for subject, scans in TWO_SESSIONS.items() for scan in scans}
    assert kept == expected, f"stage 2 keeps {sorted(kept)}"


def test_unlisted_acquisition_answer_exit_1(main_module, monkeypatch, tmp_path):
    """An answer naming 3TV9, which the prompt did not list: exit status 1 before any stage."""
    _terminal(monkeypatch, "3TV9")
    config = _stop_config(main_module, tmp_path, classic_tree(tmp_path / "s", TWO_ACQUISITIONS))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config))


def test_end_of_input_at_acquisition_prompt_exit_1(main_module, monkeypatch, tmp_path):
    """Standard input ends before an answer: exit status 1 before any stage."""
    _terminal(monkeypatch)
    config = _stop_config(main_module, tmp_path, classic_tree(tmp_path / "s", TWO_ACQUISITIONS))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config))
