"""main.py acquisition default: a NAME* prompt answer and the --acquisition-default option.

TASK-ARGDISC-BDRABCZUK-D2D3B419892D.

User decisions 2026-12-01 (stakeholder REQ recorded by red of this Task):
1. In the acquisition prompt, a listed name followed by * (for example 3TV0*) gives that acquisition folder to each
   undecided subject folder holding it; prompts then continue only for the subject folders that lack it.
2. Cascade: each later prompt also accepts NAME*, until each subject folder is decided.
3. Headless: --acquisition-default NAME, repeatable, in priority order; each undecided subject folder takes the first
   name it holds; a subject folder holding none stops a headless run (today's stop) or is prompted on a terminal. A
   main.py argument and a config field (YAML dataset.acquisition_default).
4. Replay: the --scan-choices answers file keeps one resolved line per subject folder; the replay config does not
   store acquisition_default.

An undecided subject folder: a classic subject folder in which --session keeps more than one acquisition folder, named
on no --scan-choices line and given no acquisition folder yet. The stop and the prompt of point 3 apply when
dataset.session is empty; a non-empty --session keeps every acquisition folder it matches in an undecided subject
folder, with no prompt (TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F, user decision 2026-12-03 09:20,
REQ-ARGDISC-BDRABCZUK-8208E6802FF5).

Stage 2 is read through the real run_cortical_tiles on the argv main.py built (tests/acquisition_choice_fixtures.py).
Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only; subject ids
are made up.
"""

import dataclasses
import re
from pathlib import Path

import pytest
import yaml

from tests.acquisition_choice_fixtures import (
    MAIN_GRAPH_FOLDER,
    SCAN_CHOICES_OPTION,
    SESSION_OPTION,
    classic_tree,
    graph_folders,
    replay_file,
    scan_choices_file,
    stage2_graphs_map,
)
from tests.graph_choice_fixtures import answer_last_named
from tests.main_input_autodetect_harness import (
    BATCH_CASES,
    STAGE2,
    _assert_error_contains,
    _assert_stopped,
    _batch,
    _config,
    _exit_status,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _streams,
    _terminal,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

DEFAULT_OPTION = "--acquisition-default"
ACQUISITION_DEPTH = 2  # <subject>/t1mri/<acquisition>

# aa01 and aa02 hold 3TV0, aa03 does not: 3TV0* at aa01's prompt decides aa01 and aa02, aa03 is still asked.
STAR_TREE = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV1"), "aa03": ("3TV1", "3TV2")}
STAR_ANSWERS = {"aa01": "3TV0*", "aa03": "3TV2"}
STAR_KEPT = {("aa01", "3TV0"), ("aa02", "3TV0"), ("aa03", "3TV2")}
# 3TV0* decides aa01, aa02; 3TV1* at aa03's prompt decides aa03, aa04; 3TV2* at aa05's prompt decides aa05.
CASCADE_TREE = {
    "aa01": ("3TV0", "3TV1"),
    "aa02": ("3TV0", "3TV1"),
    "aa03": ("3TV1", "3TV2"),
    "aa04": ("3TV1", "3TV2"),
    "aa05": ("3TV2", "3TV3"),
}
CASCADE_ANSWERS = {"aa01": "3TV0*", "aa03": "3TV1*", "aa05": "3TV2*"}
CASCADE_KEPT = {("aa01", "3TV0"), ("aa02", "3TV0"), ("aa03", "3TV1"), ("aa04", "3TV1"), ("aa05", "3TV2")}
# Priority 3TV1, then 3TV0, then 3TV3: aa01 takes 3TV1, aa02 3TV0, aa03 3TV3.
ORDER_TREE = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV2"), "aa03": ("3TV2", "3TV3")}
ORDER_DEFAULTS = ("3TV1", "3TV0", "3TV3")
ORDER_KEPT = {("aa01", "3TV1"), ("aa02", "3TV0"), ("aa03", "3TV3")}
# --acquisition-default 3TV0: aa01 takes it, aa02 holds none.
PARTLY_HELD_TREE = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV1", "3TV2")}
SAME_TREE = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV1")}
# --session 3TV[12] keeps 3TV1 and 3TV2 in both subject folders; aa01 holds 3TV0 too, which --session does not keep
# (user answer 2026-12-01 14:42: a default name counts only among the acquisition folders --session keeps).
NOT_KEPT_TREE = {"aa01": ("3TV0", "3TV1", "3TV2"), "aa02": ("3TV1", "3TV2")}
NOT_KEPT_SESSION = (SESSION_OPTION, "3TV[12]")
# A non-empty --session keeps every acquisition folder it matches in an undecided subject folder (user decision
# 2026-12-03 09:20, TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F).
NOT_KEPT_SESSION_MATCHES = {("aa01", "3TV1"), ("aa01", "3TV2"), ("aa02", "3TV1"), ("aa02", "3TV2")}
# Two --scan-choices lines of aa01 (3TV1, 3TV2) and --acquisition-default 3TV0, a third acquisition folder aa01 holds
# (REQ-ARGDISC-BDRABCZUK-4FBA6CC3F436; several lines of one subject folder: user decision 2026-12-03 10:45 Q1).
TWO_LINES_TREE = {"aa01": ("3TV0", "3TV1", "3TV2"), "aa02": ("3TV0", "3TV1")}
TWO_LINES = (("aa01", "3TV1"), ("aa01", "3TV2"))


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _defaults(*names: str) -> list[str]:
    """--acquisition-default repeated once per name, in the given order."""
    return [arg for name in names for arg in (DEFAULT_OPTION, name)]


def _lines_file(path: Path, lines: tuple[tuple[str, str], ...]) -> Path:
    """Write a --scan-choices table at ``path``, one (participant_id, acquisition) line per item; return ``path``."""
    rows = (("participant_id", "acquisition"), *lines)
    path.write_text("".join(f"{subject}\t{acquisition}\n" for subject, acquisition in rows))
    return path


def _stage2_acquisitions(status, argv, tmp_path, subjects) -> set[tuple[str, str]]:
    """(subject folder, acquisition folder) of each graph stage 2 keeps; fails when stage 2 did not run."""
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"
    graphs = stage2_graphs_map(argv[STAGE2], tmp_path / "stage2")
    return graph_folders(graphs, subjects, ACQUISITION_DEPTH)


def _help_entry(main_module, monkeypatch, tmp_path, option: str) -> str:
    """The options entry of ``option`` in the --help text (its first line and the indented lines after it), folded."""
    terminal = _batch(monkeypatch)
    status = _exit_status(main_module, monkeypatch, _config(main_module, tmp_path, ""), "--help")
    assert status == 0, f"--help exit status {status}"
    lines = terminal.written().splitlines()
    start = next((i for i, line in enumerate(lines) if line.lstrip().startswith(f"{option} ")), None)
    assert start is not None, f"no {option} entry in the help text"
    entry = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.startswith(" " * 3) or line.lstrip().startswith("-"):
            break
        entry.append(line)
    return " ".join(" ".join(entry).split())


# ====================== NAME* prompt answers ======================


def test_star_answer_gives_stage2_that_acquisition_for_each_holder(main_module, monkeypatch, tmp_path):
    """aa01 answers 3TV0*: stage 2 keeps 3TV0 for aa01 and aa02; aa03 keeps its own answer 3TV2."""
    terminal = _terminal(monkeypatch)
    answer_last_named(monkeypatch, terminal, STAR_ANSWERS)
    subjects = classic_tree(tmp_path / "s", STAR_TREE, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == STAR_KEPT, f"stage 2 keeps {sorted(kept)}"


def test_cascade_star_answers_decide_each_subject(main_module, monkeypatch, tmp_path):
    """3TV0* at aa01, 3TV1* at aa03, 3TV2* at aa05: three prompts decide five subject folders."""
    terminal = _terminal(monkeypatch)
    prompts, asked = answer_last_named(monkeypatch, terminal, CASCADE_ANSWERS)
    subjects = classic_tree(tmp_path / "s", CASCADE_TREE, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == CASCADE_KEPT, f"stage 2 keeps {sorted(kept)}; prompts {prompts!r}"
    assert asked == ["aa01", "aa03", "aa05"], f"subject folders asked: {asked}"


def test_star_answer_skips_prompts_of_holders(main_module, monkeypatch, tmp_path):
    """After 3TV0* at aa01's prompt, aa02 (holds 3TV0) gets no prompt; aa03 (lacks it) is asked."""
    terminal = _terminal(monkeypatch)
    prompts, asked = answer_last_named(monkeypatch, terminal, STAR_ANSWERS)
    subjects = classic_tree(tmp_path / "s", STAR_TREE, MAIN_GRAPH_FOLDER)
    _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    assert asked == ["aa01", "aa03"], f"subject folders asked: {asked}; prompts {prompts!r}"


def test_prompt_shows_star_example(main_module, monkeypatch, tmp_path):
    """The first acquisition prompt (aa01: 3TV0, 3TV1) holds an example answer 3TV0* or 3TV1*."""
    terminal = _terminal(monkeypatch)
    prompts, _asked = answer_last_named(monkeypatch, terminal, {"aa01": "3TV0", "aa02": "3TV0"})
    _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, classic_tree(tmp_path / "s", SAME_TREE)))
    assert prompts, "no acquisition prompt was read"
    assert re.search(r"(?<![\w*])3TV[01]\*", prompts[0]), f"no NAME* example in the prompt: {prompts[0]!r}"


# ====================== --acquisition-default ======================


def test_default_gives_first_held_name_in_order(main_module, monkeypatch, tmp_path):
    """No terminal, --acquisition-default 3TV1 3TV0 3TV3 (repeated): each subject folder takes the first it holds."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", ORDER_TREE, MAIN_GRAPH_FOLDER)
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, *_defaults(*ORDER_DEFAULTS))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == ORDER_KEPT, f"stage 2 keeps {sorted(kept)}"


@BATCH_CASES
def test_default_holding_none_in_batch_exit_2(main_module, monkeypatch, tmp_path, pipeline_caplog, ttys):
    """No terminal, --acquisition-default 3TV0, aa02 holds 3TV1 and 3TV2 only: exit 2 with today's stop text."""
    _streams(monkeypatch, *ttys)
    config = _stop_config(main_module, tmp_path, classic_tree(tmp_path / "s", PARTLY_HELD_TREE))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config, *_defaults("3TV0")), expected=2)
    _assert_error_contains(pipeline_caplog, "aa02", "3TV1", "3TV2", SESSION_OPTION)


def test_default_on_terminal_asks_only_subjects_holding_none(main_module, monkeypatch, tmp_path):
    """Terminal, --acquisition-default 3TV0: aa01 (holds it) is not asked, aa02 (holds none) is."""
    terminal = _terminal(monkeypatch)
    prompts, asked = answer_last_named(monkeypatch, terminal, {"aa01": "3TV1", "aa02": "3TV2"})
    subjects = classic_tree(tmp_path / "s", PARTLY_HELD_TREE, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects), *_defaults("3TV0"))
    assert asked == ["aa02"], f"subject folders asked: {asked} (exit status {status}); prompts {prompts!r}"
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == {("aa01", "3TV0"), ("aa02", "3TV2")}, f"stage 2 keeps {sorted(kept)}"


def test_default_name_held_by_no_subject_is_skipped(main_module, monkeypatch, tmp_path):
    """No terminal, --acquisition-default 3TV9 then 3TV1: no subject folder holds 3TV9, both take 3TV1."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", SAME_TREE, MAIN_GRAPH_FOLDER)
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, *_defaults("3TV9", "3TV1"))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == {("aa01", "3TV1"), ("aa02", "3TV1")}, f"stage 2 keeps {sorted(kept)}"


def test_scan_choices_line_wins_over_default(main_module, monkeypatch, tmp_path):
    """No terminal, line aa01 -> 3TV1 and --acquisition-default 3TV0: aa01 keeps 3TV1, aa02 takes 3TV0."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", SAME_TREE, MAIN_GRAPH_FOLDER)
    choices = scan_choices_file(tmp_path / "choices.tsv", {"aa01": "3TV1"})
    args = (SCAN_CHOICES_OPTION, str(choices), *_defaults("3TV0"))
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects), *args)
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == {("aa01", "3TV1"), ("aa02", "3TV0")}, f"stage 2 keeps {sorted(kept)}"


def test_two_scan_choices_lines_win_over_default(main_module, monkeypatch, tmp_path):
    """No terminal, lines aa01 -> 3TV1 and aa01 -> 3TV2, --acquisition-default 3TV0 (held by aa01): aa01 keeps 3TV1
    and 3TV2, not 3TV0; aa02 takes 3TV0."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", TWO_LINES_TREE, MAIN_GRAPH_FOLDER)
    choices = _lines_file(tmp_path / "choices.tsv", TWO_LINES)
    args = (SCAN_CHOICES_OPTION, str(choices), *_defaults("3TV0"))
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects), *args)
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == {*TWO_LINES, ("aa02", "3TV0")}, f"stage 2 keeps {sorted(kept)}"


def test_yaml_acquisition_default_feeds_stage2(main_module, monkeypatch, tmp_path):
    """A --config YAML whose dataset.acquisition_default is [3TV1, 3TV0], no terminal: the names apply in that order."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", ORDER_TREE, MAIN_GRAPH_FOLDER)
    content = dataclasses.asdict(_config(main_module, tmp_path, subjects))
    content["dataset"]["acquisition_default"] = list(ORDER_DEFAULTS)
    config_file = tmp_path / "run.yaml"
    config_file.write_text(yaml.safe_dump(content))
    status, argv = _run_stages(main_module, monkeypatch, None, "--config", str(config_file))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == ORDER_KEPT, f"stage 2 keeps {sorted(kept)}"


# ---- A default name --session does not keep (REQ-ARGDISC-BDRABCZUK-4EDCDEC89722) ----


def test_default_not_kept_by_session_takes_next_name(main_module, monkeypatch, tmp_path):
    """No terminal, --session 3TV[12], --acquisition-default 3TV0 3TV2: aa01 skips its unkept 3TV0, both take 3TV2."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", NOT_KEPT_TREE, MAIN_GRAPH_FOLDER)
    args = (*NOT_KEPT_SESSION, *_defaults("3TV0", "3TV2"))
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects), *args)
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == {("aa01", "3TV2"), ("aa02", "3TV2")}, f"stage 2 keeps {sorted(kept)}"


@pytest.mark.parametrize(
    "ttys", [(False, True), (True, False), (True, True)], ids=["stdin_not_tty", "stdout_not_tty", "terminal"]
)
def test_default_not_kept_by_session_keeps_each_session_match(main_module, monkeypatch, tmp_path, ttys):
    """--session 3TV[12], --acquisition-default 3TV0 (not kept in aa01, not held by aa02): no answer read, stage 2
    keeps 3TV1 and 3TV2 of both subject folders, with or without a terminal."""
    terminal = _streams(monkeypatch, *ttys)
    subjects = classic_tree(tmp_path / "s", NOT_KEPT_TREE, MAIN_GRAPH_FOLDER)
    args = (*NOT_KEPT_SESSION, *_defaults("3TV0"))
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects), *args)
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} answers read although --session was given"
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == NOT_KEPT_SESSION_MATCHES, f"stage 2 keeps {sorted(kept)}"


# ====================== Replay ======================


def _replayed_acquisitions(main_module, monkeypatch, tmp_path, subjects) -> set[tuple[str, str]]:
    """Run the newest replay config below tmp_path again without a terminal; return what its stage 2 keeps."""
    replay = replay_file(tmp_path)
    _batch(monkeypatch)
    status, argv = _run_stages(main_module, monkeypatch, None, "--config", str(replay))
    return _stage2_acquisitions(status, argv, tmp_path, subjects)


def test_replay_after_default_keeps_resolved_acquisitions(main_module, monkeypatch, tmp_path):
    """A headless run decided by --acquisition-default 3TV1 3TV0 3TV3: its replay keeps the same acquisitions."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", ORDER_TREE, MAIN_GRAPH_FOLDER)
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, *_defaults(*ORDER_DEFAULTS))
    assert STAGE2 in argv, f"the run with --acquisition-default did not reach stage 2 (exit status {status})"
    kept = _replayed_acquisitions(main_module, monkeypatch, tmp_path, subjects)
    assert kept == ORDER_KEPT, f"the replayed stage 2 keeps {sorted(kept)}"


def test_replay_after_star_answer_keeps_covered_acquisitions(main_module, monkeypatch, tmp_path):
    """A run answered 3TV0* (aa01, covers aa02) and 3TV2 (aa03): its replay keeps the same three acquisitions."""
    terminal = _terminal(monkeypatch)
    answer_last_named(monkeypatch, terminal, STAR_ANSWERS)
    subjects = classic_tree(tmp_path / "s", STAR_TREE, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    assert STAGE2 in argv, f"the answered run did not reach stage 2 (exit status {status})"
    kept = _replayed_acquisitions(main_module, monkeypatch, tmp_path, subjects)
    assert kept == STAR_KEPT, f"the replayed stage 2 keeps {sorted(kept)}"


def test_replay_config_holds_no_acquisition_default(main_module, monkeypatch, tmp_path):
    """A run with --acquisition-default 3TV0: the dataset mapping of its replay config holds no acquisition_default."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", SAME_TREE, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects), *_defaults("3TV0"))
    assert STAGE2 in argv, f"the run with --acquisition-default did not reach stage 2 (exit status {status})"
    dataset = yaml.safe_load(replay_file(tmp_path).read_text()).get("dataset", {})
    assert "acquisition_default" not in dataset, f"the replay config stores acquisition_default: {dataset!r}"


# ====================== --help ======================


def test_help_entry_states_first_held_name(main_module, monkeypatch, tmp_path):
    """The --acquisition-default entry of --help says each subject folder takes the first name it holds."""
    entry = _help_entry(main_module, monkeypatch, tmp_path, DEFAULT_OPTION)
    assert re.search(r"\bfirst\b", entry), f"the {DEFAULT_OPTION} help names no first-name rule: {entry!r}"
    assert "acquisition" in entry.removeprefix(DEFAULT_OPTION), f"the {DEFAULT_OPTION} help names no acquisition"
