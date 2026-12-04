"""main.py --scan-choices: a per-subject acquisition map, a TSV with participant_id and acquisition columns.

TASK-ARGDISC-BDRABCZUK-1975F8F58041, user decision 2026-11-30 15:08 (Q1 "One prompt per subject"): one --session value
cannot carry aa01 -> 3TV11 and aa02 -> 3TV10, so a per-subject channel is needed: a main.py option (named
--scan-choices by red), its DatasetConfig field (dataset.scan_choices) and replay config, and a stage 2 option.
Headless mode can pass the file; with dataset.session empty, a subject folder left with two or more acquisition folders
and no line stops with exit status 2. --session still filters first, and the file then resolves the subject folders
left with two or more; a non-empty --session keeps every match of a subject folder named on no line
(TASK-ARGDISC-BDRABCZUK-1E17A24EDF1F, user decision 2026-12-03 09:20).

- REQ-ARGDISC-BDRABCZUK-90F8C788505F (stakeholder): a different acquisition folder per subject folder in one run.
- REQ-ARGDISC-BDRABCZUK-B2983345405B: a line gives stage 2 that acquisition folder alone for its subject folder.
- REQ-ARGDISC-BDRABCZUK-22CACD23FDB3: tab-separated, header line, columns participant_id and acquisition by name.
- REQ-ARGDISC-BDRABCZUK-C7B123A3943C: config field dataset.scan_choices is the --scan-choices file.
- REQ-ARGDISC-BDRABCZUK-F0BFE2C3686D (supersedes BB6BED33018F): without a terminal and with dataset.session empty, a
  subject folder left with more than one acquisition folder and named on no line stops with exit status 2.
- REQ-ARGDISC-BDRABCZUK-C89CA66AD8E0: that stop's ERROR names the subject folder and --scan-choices.
- REQ-ARGDISC-BDRABCZUK-035049D0494C: a line naming an acquisition folder that --session leaves out (or that the subject
  folder does not hold) stops with exit status 2; a line of a subject folder outside the input does not.
- REQ-ARGDISC-BDRABCZUK-C3F983249220 (supersedes 7EB49065C90A): on a terminal, a subject folder named on a line is not
  asked.
- REQ-ARGDISC-BDRABCZUK-FFF89EF10032: the --help entry of --scan-choices names both columns.
- REQ-ARGDISC-BDRABCZUK-491848669767: the replay config gives a replayed run's stage 2 the same picks.

The exit status 2 tests also check that the option was known: argparse ends with exit status 2 on an unknown option.
Stage 2 is read through the real run_cortical_tiles on the argv main.py built (tests/acquisition_choice_fixtures.py).
Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only, made-up ids.
"""

import dataclasses
import re

import pytest
import yaml

from tests.acquisition_choice_fixtures import (
    MAIN_GRAPH_FOLDER,
    SCAN_CHOICES_OPTION,
    SESSION_OPTION,
    answer_by_subject,
    classic_tree,
    graph_folders,
    replay_file,
    scan_choices_file,
    stage2_graphs_map,
)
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

SAME_ACQUISITIONS = {"aa01": ("3TV10", "3TV11"), "aa02": ("3TV10", "3TV11")}
DIFFERENT_PICKS = {"aa01": "3TV11", "aa02": "3TV10"}
# --session 3TV1 equals no folder name: it keeps 3TV10 and 3TV11 of aa01 and 3TV10 alone of aa02.
WITH_LEFT_OUT = {"aa01": ("3TV10", "3TV11", "3TV2"), "aa02": ("3TV10", "3TV2")}
ACQUISITION_DEPTH = 2  # <subject>/t1mri/<acquisition>
UNKNOWN_OPTION = "unrecognized arguments"


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _stage2_acquisitions(status, argv, tmp_path, subjects) -> set[tuple[str, str]]:
    """(subject folder, acquisition folder) of each graph stage 2 keeps; fails when stage 2 did not run."""
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"
    graphs = stage2_graphs_map(argv[STAGE2], tmp_path / "stage2")
    return graph_folders(graphs, subjects, ACQUISITION_DEPTH)


def _replayed_stage2_acquisitions(main_module, monkeypatch, tmp_path, subjects, choices) -> set[tuple[str, str]]:
    """Run main.py on ``subjects`` with --scan-choices ``choices``, then again from its replay config with no option;
    return what the replayed stage 2 keeps (_stage2_acquisitions). Fails when the first run does not reach stage 2."""
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(choices))
    assert STAGE2 in argv, f"the --scan-choices run did not reach stage 2 (exit status {status})"
    replay = replay_file(tmp_path)

    status, argv = _run_stages(main_module, monkeypatch, None, "--config", str(replay))
    return _stage2_acquisitions(status, argv, tmp_path, subjects)


def _assert_option_known(terminal) -> None:
    assert UNKNOWN_OPTION not in terminal.written(), f"main.py refused the option: {terminal.written()!r}"


# ====================== The file gives stage 2 one acquisition folder per subject folder ======================


@pytest.mark.parametrize(
    "columns",
    [("participant_id", "acquisition"), ("acquisition", "qc", "participant_id")],
    ids=["participant_id_first", "acquisition_first_with_qc"],
)
def test_scan_choices_lines_feed_stage2(main_module, monkeypatch, tmp_path, columns):
    """No terminal, aa01 -> 3TV11 and aa02 -> 3TV10 in the file: stage 2 keeps exactly those two folders."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", SAME_ACQUISITIONS, MAIN_GRAPH_FOLDER)
    choices = scan_choices_file(tmp_path / "choices.tsv", DIFFERENT_PICKS, columns)
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(choices))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == set(DIFFERENT_PICKS.items()), f"stage 2 keeps {sorted(kept)}"


def test_scan_choices_config_field_feeds_stage2(main_module, monkeypatch, tmp_path):
    """A --config YAML whose dataset.scan_choices names the file: stage 2 keeps the folders of its lines."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", SAME_ACQUISITIONS, MAIN_GRAPH_FOLDER)
    content = dataclasses.asdict(_config(main_module, tmp_path, subjects))
    content["dataset"]["scan_choices"] = str(scan_choices_file(tmp_path / "choices.tsv", DIFFERENT_PICKS))
    config_file = tmp_path / "run.yaml"
    config_file.write_text(yaml.safe_dump(content))
    status, argv = _run_stages(main_module, monkeypatch, None, "--config", str(config_file))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == set(DIFFERENT_PICKS.items()), f"stage 2 keeps {sorted(kept)}"


def test_scan_choices_after_session_filter(main_module, monkeypatch, tmp_path):
    """--session 3TV1 leaves aa01 with 3TV10 and 3TV11, aa02 with 3TV10: the line aa01 -> 3TV11 resolves aa01."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", WITH_LEFT_OUT, MAIN_GRAPH_FOLDER)
    choices = scan_choices_file(tmp_path / "choices.tsv", {"aa01": "3TV11"})
    config = _config(main_module, tmp_path, subjects)
    args = (SESSION_OPTION, "3TV1", SCAN_CHOICES_OPTION, str(choices))
    status, argv = _run_stages(main_module, monkeypatch, config, *args)
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == {("aa01", "3TV11"), ("aa02", "3TV10")}, f"stage 2 keeps {sorted(kept)}"


def test_interactive_asks_only_subjects_without_line(main_module, monkeypatch, tmp_path):
    """Terminal, the file names aa01 only: one prompt, for aa02; stage 2 keeps aa01's line and aa02's answer."""
    terminal = _terminal(monkeypatch)
    prompts = answer_by_subject(monkeypatch, terminal, {"aa02": "3TV10"})
    subjects = classic_tree(tmp_path / "s", SAME_ACQUISITIONS, MAIN_GRAPH_FOLDER)
    choices = scan_choices_file(tmp_path / "choices.tsv", {"aa01": "3TV11"})
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(choices))
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} answers read with aa01 on a line: {prompts!r}"
    assert "aa02" in prompts[0], f"the prompt does not name aa02: {prompts[0]!r}"
    assert "aa01" not in prompts[0], f"the prompt names aa01, which has a line: {prompts[0]!r}"
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == set(DIFFERENT_PICKS.items()), f"stage 2 keeps {sorted(kept)}"


# ====================== Headless stops ======================


@BATCH_CASES
def test_subject_without_line_in_batch_exit_2(main_module, monkeypatch, tmp_path, ttys):
    """The file names aa01 only, aa02 holds 3TV10 and 3TV11, no terminal: exit status 2 before any stage."""
    terminal = _streams(monkeypatch, *ttys)
    choices = scan_choices_file(tmp_path / "choices.tsv", {"aa01": "3TV11"})
    config = _stop_config(main_module, tmp_path, classic_tree(tmp_path / "s", SAME_ACQUISITIONS))
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(choices))
    _assert_option_known(terminal)
    _assert_stopped(status, argv, expected=2)


def test_subject_without_line_error_names_subject_and_option(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """That stop logs an ERROR record naming aa02 and --scan-choices."""
    _batch(monkeypatch)
    choices = scan_choices_file(tmp_path / "choices.tsv", {"aa01": "3TV11"})
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "s", SAME_ACQUISITIONS))
    _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(choices))
    _assert_error_contains(pipeline_caplog, "aa02", SCAN_CHOICES_OPTION)


@pytest.mark.parametrize(
    ("line", "session_args"),
    [("3TV9", ()), ("3TV11", (SESSION_OPTION, "3TV10"))],
    ids=["folder_not_held", "left_out_by_session"],
)
def test_line_naming_unkept_acquisition_exit_2(main_module, monkeypatch, tmp_path, line, session_args):
    """aa01's line names 3TV9 (not held) or 3TV11 under --session 3TV10: exit status 2 before any stage."""
    terminal = _batch(monkeypatch)
    choices = scan_choices_file(tmp_path / "choices.tsv", {"aa01": line, "aa02": "3TV10"})
    config = _stop_config(main_module, tmp_path, classic_tree(tmp_path / "s", SAME_ACQUISITIONS))
    status, argv = _run_stages(main_module, monkeypatch, config, *session_args, SCAN_CHOICES_OPTION, str(choices))
    _assert_option_known(terminal)
    _assert_stopped(status, argv, expected=2)


def test_line_for_subject_folder_outside_input_runs_stage2(main_module, monkeypatch, tmp_path):
    """A line for zz99, a subject folder the input does not hold, beside lines for aa01 and aa02: stage 2 runs."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", SAME_ACQUISITIONS, MAIN_GRAPH_FOLDER)
    choices = scan_choices_file(tmp_path / "choices.tsv", {**DIFFERENT_PICKS, "zz99": "3TV1"})
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(choices))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == set(DIFFERENT_PICKS.items()), f"stage 2 keeps {sorted(kept)}"


# ====================== Help and replay ======================


def test_scan_choices_help_names_columns(main_module, monkeypatch, tmp_path):
    """The --scan-choices entry of the --help text names the participant_id and acquisition columns."""
    terminal = _batch(monkeypatch)
    status = _exit_status(main_module, monkeypatch, _config(main_module, tmp_path, ""), "--help")
    assert status == 0, f"--help exit status {status}"
    text = " ".join(terminal.written().split())
    entry = re.search(rf"(?<!\[){SCAN_CHOICES_OPTION}\b.*?(?= --[a-z]|$)", text)  # the options entry, not the usage
    assert entry is not None, f"no {SCAN_CHOICES_OPTION} entry in the help text: {text!r}"
    for column in ("participant_id", "acquisition"):
        assert column in entry[0], f"the {SCAN_CHOICES_OPTION} help does not name {column}: {entry[0]!r}"


def test_replay_gives_stage2_the_scan_choices(main_module, monkeypatch, tmp_path):
    """The replay config of a --scan-choices run, run again with no option: stage 2 keeps the same two folders."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", SAME_ACQUISITIONS, MAIN_GRAPH_FOLDER)
    choices = scan_choices_file(tmp_path / "choices.tsv", DIFFERENT_PICKS)
    kept = _replayed_stage2_acquisitions(main_module, monkeypatch, tmp_path, subjects, choices)
    assert kept == set(DIFFERENT_PICKS.items()), f"the replayed stage 2 keeps {sorted(kept)}"
