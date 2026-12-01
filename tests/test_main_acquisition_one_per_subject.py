"""main.py keeps at most one t1mri acquisition folder per subject folder in non-BIDS mode (one visit now).

TASK-ARGDISC-BDRABCZUK-1975F8F58041, user decision 2026-11-30 14:08 ("One visit now, CT Task"): cortical_tiles keys
the crops of a subject folder by the subject alone outside BIDS mode, so two acquisitions of one subject folder would
overwrite each other's crops. Until a cortical_tiles Task adds a per-acquisition crop key, the acquisition prompt
refuses an answer selecting two or more acquisition folders of one subject folder (the answer * included), says why
and asks again; without a terminal, a --session value matching two or more acquisition folders of one subject folder
stops the run with exit status 2, naming the subject folder and the matching acquisition folders.

User decisions 2026-11-30 14:22: "Keep * for BIDS only" (on a classic tree * is refused with the reason, then asked
again), "Prompt among the matches" (on a terminal, a --session value matching two or more acquisition folders of one
subject folder asks which one), "Exact name wins" (a --session value equal to an acquisition folder name selects that
folder alone, so --session 3TV1 picks 3TV1 and not 3TV10, while --session 3TV still matches both).

- REQ-ARGDISC-BDRABCZUK-84A1211DEFA0 (asked again): a refused answer is followed by another read; no stage runs on it.
- REQ-ARGDISC-BDRABCZUK-06FBEC7B0E59 (refusal): the refusal names the subject folder and its selected acquisitions.
- REQ-ARGDISC-BDRABCZUK-30263F4A500D (reason): the refusal contains "one acquisition folder per subject folder".
- REQ-ARGDISC-BDRABCZUK-CBA25598CBE9 (supersedes E2D5C6128283 and 807519FDE4EC, user decision 2026-11-30 15:08 "One
  prompt per subject"): the answer of a subject folder's acquisition prompt is the only acquisition of that subject
  folder in stage 2.
- REQ-ARGDISC-BDRABCZUK-BB6BED33018F (supersedes F6CD093D3186 and 49C893DAAC81, headless exit 2): --session equal to no
  acquisition folder name and matching the start of two acquisition folder names of one subject folder; equal to one of
  them, the run goes on.
- REQ-ARGDISC-BDRABCZUK-2CA368F2110F (headless ERROR): that stop's ERROR names the subject folder and the matches.
- REQ-ARGDISC-BDRABCZUK-7EB49065C90A (supersedes CE10FFFC565A and 27E49717BCC2, terminal): that --session value asks the
  acquisition prompt of the subject folder, naming it; it lists the matches (REQ-ARGDISC-BDRABCZUK-DADA0ADF7D25).

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only, laid by
tests/classic_acquisition_fixtures.py through tests/acquisition_choice_fixtures.py; subject ids are made up.
"""

import pytest

from tests.acquisition_choice_fixtures import (
    ANSWER_EVERY,
    MAIN_GRAPH_FOLDER,
    SESSION_OPTION,
    answer_by_subject,
    assert_session_runs_stage2,
    classic_tree,
    graph_folders,
    stage2_graphs_map,
)
from tests.main_input_autodetect_harness import (
    BATCH_CASES,
    STAGE2,
    _assert_error_contains,
    _assert_stopped,
    _batch,
    _config,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _streams,
    _terminal,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

TWO_FOR_ONE_SUBJECT = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0",)}
ONE_PER_SUBJECT_ANSWERABLE = {"aa01": ("3TV1", "3TV10"), "aa02": ("3TV2", "3TV10")}
TEN_AFTER_ONE = {"aa01": ("3TV1", "3TV10"), "aa02": ("3TV1",)}
# No acquisition folder is named 3TV1: --session 3TV1 matches the start of 3TV10 and 3TV11 of aa01.
TEN_ELEVEN = {"aa01": ("3TV10", "3TV11"), "aa02": ("3TV12",)}
REFUSAL_REASON = "one acquisition folder per subject folder"
ACQUISITION_DEPTH = 2  # <subject>/t1mri/<acquisition>


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _stage2_acquisitions(status, argv, tmp_path, subjects) -> set[tuple[str, str]]:
    """(subject folder, acquisition folder) of each graph stage 2 keeps; fails when stage 2 did not run."""
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"
    return graph_folders(stage2_graphs_map(argv[STAGE2], tmp_path / "stage2"), subjects, ACQUISITION_DEPTH)


# ====================== Interactive: refuse, say why, ask again ======================


@pytest.mark.parametrize("refused", ["3TV0,3TV1", ANSWER_EVERY], ids=["two_named", "answer_every"])
def test_two_acquisitions_of_one_subject_answer_is_asked_again(main_module, monkeypatch, tmp_path, refused):
    """aa01 holds 3TV0 and 3TV1: the first answer selects both, a second answer (3TV1) is read and reaches stage 2."""
    terminal = _terminal(monkeypatch, refused, "3TV1")
    subjects = classic_tree(tmp_path / "s", TWO_FOR_ONE_SUBJECT, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    assert terminal.stdin.reads == 2, f"{terminal.stdin.reads} answer(s) read after the refused answer {refused!r}"
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == {("aa01", "3TV1"), ("aa02", "3TV0")}, f"stage 2 keeps {sorted(kept)}"


def test_refused_answer_runs_no_stage(main_module, monkeypatch, tmp_path):
    """The refused answer 3TV0,3TV1 runs no stage: another answer is read, then end of input stops the run."""
    terminal = _terminal(monkeypatch, "3TV0,3TV1")
    config = _stop_config(main_module, tmp_path, classic_tree(tmp_path / "s", TWO_FOR_ONE_SUBJECT))
    status, argv = _run_stages(main_module, monkeypatch, config)
    assert terminal.stdin.reads == 2, f"{terminal.stdin.reads} answer(s) read: the refused answer was not asked again"
    _assert_stopped(status, argv)


def test_one_acquisition_per_subject_answer_is_kept(main_module, monkeypatch, tmp_path):
    """aa01's prompt answered 3TV1, aa02's 3TV2 (one prompt per subject folder): stage 2 keeps those two folders."""
    terminal = _terminal(monkeypatch)
    answer_by_subject(monkeypatch, terminal, {"aa01": "3TV1", "aa02": "3TV2"})
    subjects = classic_tree(tmp_path / "s", ONE_PER_SUBJECT_ANSWERABLE, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    assert terminal.stdin.reads == 2, f"{terminal.stdin.reads} answers read for two subject folders to choose for"
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == {("aa01", "3TV1"), ("aa02", "3TV2")}, f"stage 2 keeps {sorted(kept)}"


def _refusal_text(main_module, monkeypatch, tmp_path, pipeline_caplog, refused: str) -> str:
    """The text a refused answer adds on TWO_FOR_ONE_SUBJECT (terminal lines or log records), beside an accepted run."""
    tree = classic_tree(tmp_path / "s", TWO_FOR_ONE_SUBJECT)
    accepted = _terminal(monkeypatch, "3TV0")
    _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, tree))
    seen_lines = set(accepted.written().splitlines())
    seen_messages = {record.getMessage() for record in pipeline_caplog.records}

    refusal = _terminal(monkeypatch, refused, "3TV0")
    _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, tree))
    added = [line for line in refusal.written().splitlines() if line not in seen_lines]
    added += [record.getMessage() for record in pipeline_caplog.records if record.getMessage() not in seen_messages]
    return "\n".join(added)


def test_refusal_names_subject_and_selected_acquisitions(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """The text a refused answer adds (terminal lines or log records) names aa01, 3TV0 and 3TV1."""
    text = _refusal_text(main_module, monkeypatch, tmp_path, pipeline_caplog, "3TV0,3TV1")
    for name in ("aa01", "3TV0", "3TV1"):
        assert name in text, f"the refusal lacks {name!r}: {text!r}"


@pytest.mark.parametrize("refused", [ANSWER_EVERY, "3TV0,3TV1"], ids=["answer_every", "two_named"])
def test_refusal_states_one_acquisition_folder_per_subject_folder(
    main_module, monkeypatch, tmp_path, pipeline_caplog, refused
):
    """Classic tree: the answer * (or two acquisitions of aa01) is refused with the reason, then asked again."""
    text = _refusal_text(main_module, monkeypatch, tmp_path, pipeline_caplog, refused)
    assert REFUSAL_REASON in text, f"the refusal of {refused!r} lacks {REFUSAL_REASON!r}: {text!r}"


# ====================== Headless: --session matching two acquisitions of one subject ======================


@BATCH_CASES
@pytest.mark.parametrize(
    "case",
    [("3TV", TWO_FOR_ONE_SUBJECT), ("3TV1", TEN_ELEVEN)],
    ids=["prefix_of_both", "start_of_3TV10_and_3TV11"],
)
def test_session_matching_two_acquisitions_in_batch_exit_2(main_module, monkeypatch, tmp_path, ttys, case):
    """--session equal to no acquisition folder name, matching the start of two of aa01, no terminal: exit status 2."""
    session, tree = case
    _streams(monkeypatch, *ttys)
    config = _stop_config(main_module, tmp_path, classic_tree(tmp_path / "subjects", tree))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config, SESSION_OPTION, session), expected=2)


def test_session_matching_one_acquisition_per_subject_in_batch_runs_stage2(main_module, monkeypatch, tmp_path):
    """--session 3TV1$ matches 3TV1 only, one acquisition folder per subject folder: the run goes on to stage 2."""
    assert_session_runs_stage2(main_module, monkeypatch, tmp_path, TEN_AFTER_ONE, "3TV1$")


def test_session_equal_to_an_acquisition_in_batch_runs_stage2(main_module, monkeypatch, tmp_path):
    """--session 3TV1 equals aa01's 3TV1 (exact name wins over 3TV10): no stop, the run goes on to stage 2."""
    assert_session_runs_stage2(main_module, monkeypatch, tmp_path, TEN_AFTER_ONE, "3TV1")


def test_session_stop_names_subject_and_matching_acquisitions(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """--session 3TV1 on aa01 holding 3TV10 and 3TV11 (no 3TV1 folder): the ERROR names aa01, 3TV10 and 3TV11."""
    _batch(monkeypatch)
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "subjects", TEN_ELEVEN))
    _run_stages(main_module, monkeypatch, config, SESSION_OPTION, "3TV1")
    _assert_error_contains(pipeline_caplog, "aa01", "3TV10", "3TV11")


# ====================== Interactive: --session matching two acquisitions of one subject ======================


def test_matching_acquisition_prompt_names_subject_and_matches(main_module, monkeypatch, tmp_path):
    """--session 3TV1 on a terminal, aa01 holding 3TV10 and 3TV11: one answer read after a prompt naming all three."""
    terminal = _terminal(monkeypatch, "3TV11")
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "subjects", TEN_ELEVEN))
    _run_stages(main_module, monkeypatch, config, SESSION_OPTION, "3TV1")
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} answers read for --session matching two of aa01"
    for name in ("aa01", "3TV10", "3TV11"):
        assert name in terminal.written(), f"the prompt lacks {name!r}: {terminal.written()!r}"


def test_matching_acquisition_answer_feeds_stage2_that_acquisition(main_module, monkeypatch, tmp_path):
    """Answer 3TV11 for aa01: stage 2 takes aa01's graphs from 3TV11 alone and keeps aa02's 3TV12."""
    _terminal(monkeypatch, "3TV11")
    subjects = classic_tree(tmp_path / "subjects", TEN_ELEVEN, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(
        main_module, monkeypatch, _config(main_module, tmp_path, subjects), SESSION_OPTION, "3TV1"
    )
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == {("aa01", "3TV11"), ("aa02", "3TV12")}, f"stage 2 keeps {sorted(kept)}"
