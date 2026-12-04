"""main.py on a classic tree: a one-name answer, and the --session matches of t1mri acquisition folders.

TASK-ARGDISC-BDRABCZUK-1975F8F58041 put a one-acquisition-per-subject-folder limit on the acquisition choice (user
decision 2026-11-30 14:08). TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F lifts it once cortical_tiles keys a classic scan by
its subject plus its t1mri acquisition folder: an answer selecting several acquisition folders of one subject folder is
no longer refused (tests/test_main_acquisition_several_per_subject.py), and a non-empty --session keeps every
acquisition folder it matches, with no prompt, with or without a terminal (user decision 2026-12-03 09:20, replacing
the 2026-11-30 14:22 answer "Prompt among the matches"). Still in force from 2026-11-30 14:22: "Exact name wins" (a
--session value equal to an acquisition folder name selects that folder alone, so --session 3TV1 picks 3TV1 and not
3TV10, while --session 3TV still matches both).

- REQ-ARGDISC-BDRABCZUK-61B881BD65AD (supersedes CBA25598CBE9): an answer naming one acquisition folder of a subject
  folder gives stage 2 that acquisition folder alone for that subject folder.
- REQ-ARGDISC-BDRABCZUK-F0BFE2C3686D (supersedes BB6BED33018F): without a terminal a run stops with exit status 2 only
  when dataset.session is empty; a --session value equal to an acquisition folder name, or matching one acquisition
  folder per subject folder, lets the run go on.
- REQ-ARGDISC-BDRABCZUK-8208E6802FF5 (supersedes 2CA368F2110F): a --session value matching the start of two
  acquisition folder names of one subject folder gives stage 2 both, with no answer read, terminal or not.

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only, laid by
tests/classic_acquisition_fixtures.py through tests/acquisition_choice_fixtures.py; subject ids are made up.
"""

import pytest

from tests.acquisition_choice_fixtures import (
    MAIN_GRAPH_FOLDER,
    SESSION_OPTION,
    answer_by_subject,
    assert_session_runs_stage2,
    classic_tree,
    graph_folders,
    stage2_graphs_map,
)
from tests.main_input_autodetect_harness import (
    STAGE2,
    _config,
    _main_module_under_test,
    _run_stages,
    _streams,
    _terminal,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

TWO_FOR_ONE_SUBJECT = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0",)}
ONE_PER_SUBJECT_ANSWERABLE = {"aa01": ("3TV1", "3TV10"), "aa02": ("3TV2", "3TV10")}
TEN_AFTER_ONE = {"aa01": ("3TV1", "3TV10"), "aa02": ("3TV1",)}
# No acquisition folder is named 3TV1: --session 3TV1 matches the start of 3TV10 and 3TV11 of aa01 and 3TV12 of aa02.
TEN_ELEVEN = {"aa01": ("3TV10", "3TV11"), "aa02": ("3TV12",)}
ACQUISITION_DEPTH = 2  # <subject>/t1mri/<acquisition>
STREAMS = pytest.mark.parametrize(
    "ttys", [(False, True), (True, False), (True, True)], ids=["stdin_not_tty", "stdout_not_tty", "terminal"]
)


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _stage2_acquisitions(status, argv, tmp_path, subjects) -> set[tuple[str, str]]:
    """(subject folder, acquisition folder) of each graph stage 2 keeps; fails when stage 2 did not run."""
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"
    return graph_folders(stage2_graphs_map(argv[STAGE2], tmp_path / "stage2"), subjects, ACQUISITION_DEPTH)


# ====================== Interactive: an answer naming one acquisition folder ======================


def test_one_acquisition_per_subject_answer_is_kept(main_module, monkeypatch, tmp_path):
    """aa01's prompt answered 3TV1, aa02's 3TV2 (one prompt per subject folder): stage 2 keeps those two folders."""
    terminal = _terminal(monkeypatch)
    answer_by_subject(monkeypatch, terminal, {"aa01": "3TV1", "aa02": "3TV2"})
    subjects = classic_tree(tmp_path / "s", ONE_PER_SUBJECT_ANSWERABLE, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    assert terminal.stdin.reads == 2, f"{terminal.stdin.reads} answers read for two subject folders to choose for"
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == {("aa01", "3TV1"), ("aa02", "3TV2")}, f"stage 2 keeps {sorted(kept)}"


# ====================== --session matching one acquisition folder per subject folder ======================


def test_session_matching_one_acquisition_per_subject_in_batch_runs_stage2(main_module, monkeypatch, tmp_path):
    """--session 3TV1$ matches 3TV1 only, one acquisition folder per subject folder: the run goes on to stage 2."""
    assert_session_runs_stage2(main_module, monkeypatch, tmp_path, TEN_AFTER_ONE, "3TV1$")


def test_session_equal_to_an_acquisition_in_batch_runs_stage2(main_module, monkeypatch, tmp_path):
    """--session 3TV1 equals aa01's 3TV1 (exact name wins over 3TV10): no stop, the run goes on to stage 2."""
    assert_session_runs_stage2(main_module, monkeypatch, tmp_path, TEN_AFTER_ONE, "3TV1")


# ====================== --session matching two acquisition folders of one subject folder ======================


@STREAMS
@pytest.mark.parametrize(
    ("session", "tree", "expected"),
    [
        ("3TV", TWO_FOR_ONE_SUBJECT, {("aa01", "3TV0"), ("aa01", "3TV1"), ("aa02", "3TV0")}),
        ("3TV1", TEN_ELEVEN, {("aa01", "3TV10"), ("aa01", "3TV11"), ("aa02", "3TV12")}),
    ],
    ids=["prefix_of_both", "start_of_3TV10_and_3TV11"],
)
def test_session_matching_two_acquisitions_feeds_stage2_both(  # noqa: PLR0913 - pytest fixtures and parameters
    main_module, monkeypatch, tmp_path, ttys, session, tree, expected
):
    """--session equal to no acquisition folder name, matching the start of two of aa01: no answer read, stage 2
    keeps both, with or without a terminal."""
    terminal = _streams(monkeypatch, *ttys)
    subjects = classic_tree(tmp_path / "subjects", tree, MAIN_GRAPH_FOLDER)
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, SESSION_OPTION, session)
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} answers read although --session {session} was given"
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == expected, f"stage 2 keeps {sorted(kept)}"
