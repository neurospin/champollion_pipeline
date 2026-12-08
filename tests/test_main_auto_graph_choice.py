"""main.py --auto on the graph choices: labelling sets of a subject folder, then graph folders of a scan.

Task TASK-AUTO-BDRABCZUK-46E70297B19A (AUTO epic, user rule: --auto takes the first available candidate at every choice,
REQ-AUTO-BDRABCZUK-5B7BB04094F5; user rule 2026-11-30: every automatic pick is logged with its candidates). With --auto
the graph label and graph folder choices of scan_choice_graphs.choose_graphs take their first candidate in natural
order, the order their prompts list them in, and write it to the answers file, as an answer typed at the prompt would.

- REQ-AUTO-BDRABCZUK-38F63CEEE8FF: an undecided subject folder of two or more labelling sets gets the first labelling
  set in the graph_label column; a subject folder a --scan-choices line decides keeps its value.
- REQ-AUTO-BDRABCZUK-107C0508DC22: a scan whose kept graphs hold two or more graphs of one hemisphere gets the first of
  its graph folders in the graph_folder column, also after a labelling set picked by --auto.
- REQ-AUTO-BDRABCZUK-DF979FE5ADF5 (reused): each pick is one INFO record naming the choice, its candidates, the pick.
- REQ-AUTO-BDRABCZUK-E45E0AF824C7 (reused): on a terminal, no answer is read and stage 2 runs.

Requirement ids are the roots. Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts).
Trees: names only (tests/graph_choice_fixtures.py).
"""

import logging

import pytest

from champollion_pipeline.utils.scan_choices import read_scan_choices
from tests.graph_choice_fixtures import (
    FIRST_ANALYSIS,
    FOLDS,
    GRAPH_LABEL_COLUMN,
    SCAN_CHOICES_OPTION,
    choices_file,
    discovery_config,
    graph_folders_tree,
    labelled_tree,
    subject_relative,
)
from tests.main_input_autodetect_harness import (
    STAGE2,
    _batch,
    _config,
    _effective_config,
    _main_module_under_test,
    _run_stages,
    _streams,
    _terminal,
)

pytestmark = pytest.mark.unit  # noqa: V107

AUTO_OPTION = "--auto"
AUTO_TTYS = pytest.mark.parametrize(
    "ttys",
    [(False, True), (True, False), (True, True)],
    ids=["stdin_not_tty", "stdout_not_tty", "terminal"],
)
# Natural order lists v2 before v10 (lexical order would put v10 first); auto comes before manual either way.
LABEL_SETS = {"aa01": ("v10", "v2"), "aa02": ("auto", "manual")}
FIRST_LABELS = {"aa01": "v2", "aa02": "auto"}
# aa01: one graph per side in each of two analyses (two graphs of each hemisphere); natural order puts analysis2 first.
SECOND_FOLDER = f"analysis10/{FOLDS}/0_auto"
FIRST_FOLDER = f"analysis2/{FOLDS}/0_auto"
TWO_FOLDERS = {"aa01": (SECOND_FOLDER, FIRST_FOLDER), "aa02": (FIRST_FOLDER,)}
# aa01: labels auto (two folders) and manual; --auto takes auto, then the first of auto's two graph folders.
AUTO_PICKED = f"{FIRST_ANALYSIS}/{FOLDS}/0_auto"
SHARED_LABEL = (AUTO_PICKED, f"{FIRST_ANALYSIS}/{FOLDS}/deepcnn_session_auto", f"{FIRST_ANALYSIS}/{FOLDS}/0_manual")


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _labels_config(main_module, tmp_path, tree=None):
    subjects = labelled_tree(tmp_path / "subjects", tree or LABEL_SETS)
    return discovery_config(_config(main_module, tmp_path, subjects))


def _folders_config(main_module, tmp_path, tree=None):
    subjects = graph_folders_tree(tmp_path / "subjects", tree or TWO_FOLDERS)
    return discovery_config(_config(main_module, tmp_path, subjects))


def _answers(effective) -> dict:
    """The lines of the answers file main.py ran the pipeline with; fails when it set none."""
    path = effective.dataset.scan_choices
    assert path, "dataset.scan_choices is empty: no answers file was written"
    return read_scan_choices(path)


# ====================== Labelling sets ======================


@AUTO_TTYS
def test_auto_undecided_subject_folders_take_first_labelling_set(main_module, monkeypatch, tmp_path, ttys):
    """--auto, aa01 holds labels v10 and v2, aa02 auto and manual: the answers file gives aa01 v2 and aa02 auto in its
    graph_label column (REQ-AUTO-BDRABCZUK-38F63CEEE8FF)."""
    _streams(monkeypatch, *ttys)
    answers = _answers(_effective_config(main_module, monkeypatch, _labels_config(main_module, tmp_path), AUTO_OPTION))
    for subject, label in FIRST_LABELS.items():
        assert subject in answers, f"the answers file has no line for {subject}: {sorted(answers)}"
        assert answers[subject].graph_label == label, (
            f"graph_label of {subject} is {answers[subject].graph_label!r}, expected {label!r}"
        )


def test_auto_keeps_scan_choices_graph_label(main_module, monkeypatch, tmp_path):
    """--auto, a --scan-choices line gives aa01 v10: aa01 keeps v10, and only the undecided aa02 takes its first
    labelling set, auto (REQ-AUTO-BDRABCZUK-38F63CEEE8FF)."""
    _batch(monkeypatch)
    choices = choices_file(tmp_path / "choices.tsv", {"aa01": {GRAPH_LABEL_COLUMN: "v10"}})
    config = _labels_config(main_module, tmp_path)
    answers = _answers(
        _effective_config(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(choices), AUTO_OPTION)
    )
    assert answers["aa01"].graph_label == "v10", f"graph_label of aa01 is {answers['aa01'].graph_label!r}, not v10"
    assert answers.get("aa02") is not None, f"the answers file has no line for aa02: {sorted(answers)}"
    assert answers["aa02"].graph_label == "auto", f"graph_label of aa02 is {answers['aa02'].graph_label!r}, not auto"


# ====================== Graph folders ======================


@AUTO_TTYS
def test_auto_open_scans_take_first_graph_folder(main_module, monkeypatch, tmp_path, ttys):
    """--auto, aa01 holds one graph per side in analysis10 and in analysis2: the answers file gives aa01 the analysis2
    graph folder, relative to its subject folder, in its graph_folder column (REQ-AUTO-BDRABCZUK-107C0508DC22)."""
    _streams(monkeypatch, *ttys)
    answers = _answers(_effective_config(main_module, monkeypatch, _folders_config(main_module, tmp_path), AUTO_OPTION))
    assert "aa01" in answers, f"the answers file has no line for aa01: {sorted(answers)}"
    expected = (subject_relative(FIRST_FOLDER),)
    assert answers["aa01"].graph_folders == expected, (
        f"graph_folder of aa01 is {answers['aa01'].graph_folders!r}, expected {expected!r}"
    )


def test_auto_label_pick_then_graph_folder_pick(main_module, monkeypatch, tmp_path):
    """--auto, aa01 holds 0_auto, deepcnn_session_auto and 0_manual: aa01 takes the labelling set auto, then the first
    of its two auto graph folders, 0_auto (REQ-AUTO-BDRABCZUK-107C0508DC22)."""
    _batch(monkeypatch)
    config = _folders_config(main_module, tmp_path, {"aa01": SHARED_LABEL})
    answers = _answers(_effective_config(main_module, monkeypatch, config, AUTO_OPTION))
    assert "aa01" in answers, f"the answers file has no line for aa01: {sorted(answers)}"
    assert answers["aa01"].graph_label == "auto", f"graph_label of aa01 is {answers['aa01'].graph_label!r}, not auto"
    expected = (subject_relative(AUTO_PICKED),)
    assert answers["aa01"].graph_folders == expected, (
        f"graph_folder of aa01 is {answers['aa01'].graph_folders!r}, expected {expected!r}"
    )


# ====================== Logging and no prompt ======================

# choice -> (config builder, words of the prompt question naming aa01, candidates of aa01, pick)
LOGGED_PICKS = {
    "labelling_set": (_labels_config, "labelling set of aa01", ("v2", "v10"), "v2"),
    "graph_folder": (
        _folders_config,
        "graph folder of aa01",
        (subject_relative(FIRST_FOLDER), subject_relative(SECOND_FOLDER)),
        subject_relative(FIRST_FOLDER),
    ),
}


@pytest.mark.parametrize("choice", sorted(LOGGED_PICKS))
def test_auto_graph_pick_logs_one_info_record(main_module, monkeypatch, tmp_path, pipeline_caplog, choice):
    """No terminal, --auto: the pick of aa01 is one INFO record naming the choice in the words of its prompt question,
    each candidate and the pick (REQ-AUTO-BDRABCZUK-DF979FE5ADF5)."""
    _batch(monkeypatch)
    make, name, candidates, pick = LOGGED_PICKS[choice]
    _effective_config(main_module, monkeypatch, make(main_module, tmp_path), AUTO_OPTION)
    messages = [record.getMessage() for record in pipeline_caplog.records if record.levelno == logging.INFO]
    records = [
        message
        for message in messages
        if name in message.lower() and all(candidate in message for candidate in candidates)
    ]
    assert len(records) == 1, f"{len(records)} INFO records name {name!r} and {candidates}: {messages}"
    assert pick in records[0], f"the INFO record does not name the pick {pick!r}: {records[0]!r}"


@pytest.mark.parametrize("choice", sorted(LOGGED_PICKS))
def test_auto_on_terminal_reads_no_graph_answer(main_module, monkeypatch, tmp_path, choice):
    """On a terminal with no answer to give, --auto: no answer is read and stage 2 runs
    (REQ-AUTO-BDRABCZUK-E45E0AF824C7)."""
    terminal = _terminal(monkeypatch)
    make = LOGGED_PICKS[choice][0]
    status, argv = _run_stages(main_module, monkeypatch, make(main_module, tmp_path), AUTO_OPTION)
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} answers read on a terminal with --auto"
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"
