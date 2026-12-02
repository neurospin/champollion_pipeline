"""main.py chooses one graph folder per scan when stage 2 would keep the first of several graphs of one hemisphere.

TASK-ARGDISC-BDRABCZUK-62ACD28D4BFD, user answer 2026-12-02 11:44 (Q3): "no new flag. One graph folder per scan, in a
new graph_folder column of --scan-choices." On a terminal main.py asks one graph folder prompt per such scan, listing
the graph folders relative to the subject folder (user rule 2026-11-30 "If there are choices make them interractive").

- REQ-ARGDISC-BDRABCZUK-DCBD36EFB761: a graph folder prompt naming the subject folder of such a scan, before any
  stage; none for one graph per hemisphere.
- REQ-ARGDISC-BDRABCZUK-B614EC72E3E8: the prompt lists the graph folders, relative to the subject folder, in natural
  order.
- REQ-ARGDISC-BDRABCZUK-BDD188362C2B: the answer gives stage 2 the graphs of that folder alone for that scan.
- REQ-ARGDISC-BDRABCZUK-6B6A5824DF58: a --scan-choices graph_folder value gives stage 2 the graphs of that folder
  alone for its subject folder (no terminal).
- REQ-ARGDISC-BDRABCZUK-EBF5588E9EC4: the replay config gives a replayed run's stage 2 the answered graph folder.
- REQ-ARGDISC-BDRABCZUK-5B66E69D17BA: an answer naming two graph folders is refused and asked again.
- REQ-ARGDISC-BDRABCZUK-D718E64E1983 (NAME* answer 12:02): an answer PATH* gives stage 2 the folder at PATH for each
  later undecided scan whose subject folder holds PATH.
- REQ-ARGDISC-BDRABCZUK-E5E5475D85C9 (NAME* answer 12:02): after PATH*, no graph folder prompt for a later scan whose
  subject folder holds PATH; the others are still asked.
- REQ-ARGDISC-BDRABCZUK-E1E17199DF27 (label answer 12:02): a graph folder prompt for a subject folder whose kept
  labelling set holds more than one graph of one hemisphere of one scan (0_auto and deepcnn_session_auto, label auto).

Requirement ids are the roots.

Stage 2 is read through the real run_cortical_tiles on the argv main.py built (tests/graph_choice_fixtures.py).
Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only.
"""

import shutil

import pytest

from tests.acquisition_choice_fixtures import replay_file
from tests.graph_choice_fixtures import (
    FIRST_ANALYSIS,
    FOLDS,
    GRAPH_FOLDER_COLUMN,
    GRAPH_LABEL_OPTION,
    REPLAY_OUTPUT,
    SCAN_CHOICES_OPTION,
    SECOND_ANALYSIS,
    answer_last_named,
    assert_keeps,
    choices_file,
    discovery_config,
    graph_folders_tree,
    stage2_folders,
    subject_relative,
)
from tests.main_input_autodetect_harness import (
    STAGE2,
    _batch,
    _config,
    _main_module_under_test,
    _run_stages,
    _terminal,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

TWO_ANALYSES = (f"{FIRST_ANALYSIS}/{FOLDS}/0_auto", f"{SECOND_ANALYSIS}/{FOLDS}/0_auto")
TWO_GRAPHS = {"aa01": TWO_ANALYSES, "aa02": (TWO_ANALYSES[0],)}
ONE_GRAPH_EACH = {"aa01": (TWO_ANALYSES[0],), "aa02": (TWO_ANALYSES[1],)}
SECOND = subject_relative(TWO_ANALYSES[1])  # the answer: aa01's graphs of second_analysis
# a2 before a10 in natural order (runs of digits compared as numbers), a10 before a2 in plain order
NATURAL = (f"a10/{FOLDS}/0_auto", f"a2/{FOLDS}/0_auto")
THIRD = subject_relative(f"third_analysis/{FOLDS}/0_auto")
# aa01 answers SECOND*: aa02 holds it and is given it unasked; aa03 lacks it and is asked (THIRD).
STAR_TREE = {"aa01": TWO_ANALYSES, "aa02": TWO_ANALYSES, "aa03": (TWO_ANALYSES[0], f"third_analysis/{FOLDS}/0_auto")}
STAR_ANSWERS = {"aa01": f"{SECOND}*", "aa02": subject_relative(TWO_ANALYSES[0]), "aa03": THIRD}
STAR_KEPT = {"aa01": SECOND, "aa02": SECOND, "aa03": THIRD}
# 0_auto and deepcnn_session_auto share the label auto (user answer 2026-12-02 12:02): one labelling set, two graphs
# the acquisition folder name tests/conftest.py _stub_stage2_skeletons gives the skeletons it lays
STUB_ACQUISITION = "acquisition"
SHARED_LABEL = (f"{FIRST_ANALYSIS}/{FOLDS}/0_auto", f"{FIRST_ANALYSIS}/{FOLDS}/deepcnn_session_auto")


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _tree(main_module, tmp_path, tree=None):
    """(subjects folder, config on graph discovery) of the graph folders tree ``tree`` (TWO_GRAPHS by default)."""
    subjects = graph_folders_tree(tmp_path / "subjects", tree or TWO_GRAPHS)
    return subjects, discovery_config(_config(main_module, tmp_path, subjects))


def _drop_stub_skeleton_folders(subjects):
    """Remove the <subject>/t1mri/acquisition folders the autouse conftest stub _stub_stage2_skeletons lays during a
    stage 2 read, so a replayed run's acquisition choice sees the tree's own acquisition folder alone."""
    for stray in sorted(subjects.glob(f"*/t1mri/{STUB_ACQUISITION}")):
        shutil.rmtree(stray)


def test_graph_folder_prompt_names_the_subject_folder(main_module, monkeypatch, tmp_path):
    """aa01 holds 0_auto graphs in two analysis folders on a terminal: one answer read, after a prompt naming aa01."""
    terminal = _terminal(monkeypatch)
    prompts, asked = answer_last_named(monkeypatch, terminal, {"aa01": SECOND})
    _run_stages(main_module, monkeypatch, _tree(main_module, tmp_path)[1])
    assert asked == ["aa01"], f"subject folders asked: {asked}; prompts {prompts!r}"
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} answers read for one scan with two graph folders"


def test_one_graph_per_hemisphere_asks_nothing(main_module, monkeypatch, tmp_path):
    """One graph per hemisphere of each scan on a terminal: no answer read, stage 2 runs."""
    terminal = _terminal(monkeypatch)
    status, argv = _run_stages(main_module, monkeypatch, _tree(main_module, tmp_path, ONE_GRAPH_EACH)[1])
    assert terminal.stdin.reads == 0, "an answer was read for scans of one graph per hemisphere"
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"


def test_graph_folder_prompt_lists_folders_in_natural_order(main_module, monkeypatch, tmp_path):
    """The prompt lists t1mri/3TV0/a2/folds/3.1/0_auto before t1mri/3TV0/a10/folds/3.1/0_auto."""
    terminal = _terminal(monkeypatch)
    answer_last_named(monkeypatch, terminal, {"aa01": subject_relative(NATURAL[1])})
    _run_stages(main_module, monkeypatch, _tree(main_module, tmp_path, {"aa01": NATURAL})[1])
    written = terminal.written()
    tenth, second = (written.find(subject_relative(folder)) for folder in NATURAL)
    assert second >= 0 and tenth >= 0, f"the prompt lacks a folder relative to aa01: {written!r}"
    assert second < tenth, f"a10 is listed before a2: {written!r}"


def test_graph_folder_answer_gives_stage2_that_folder(main_module, monkeypatch, tmp_path):
    """aa01 answers its second_analysis folder: stage 2 keeps for aa01 the graphs of that folder alone."""
    terminal = _terminal(monkeypatch)
    answer_last_named(monkeypatch, terminal, {"aa01": SECOND})
    subjects, config = _tree(main_module, tmp_path)
    kept = stage2_folders(*_run_stages(main_module, monkeypatch, config), tmp_path, subjects)
    assert_keeps(kept, "aa01", SECOND)


def test_scan_choices_graph_folder_gives_stage2_that_folder(main_module, monkeypatch, tmp_path):
    """Line aa01 -> its second_analysis folder in the graph_folder column, no terminal: stage 2 keeps that folder."""
    _batch(monkeypatch)
    subjects, config = _tree(main_module, tmp_path)
    table = choices_file(tmp_path / "choices.tsv", {"aa01": {GRAPH_FOLDER_COLUMN: SECOND}})
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(table))
    assert_keeps(stage2_folders(status, argv, tmp_path, subjects), "aa01", SECOND)


def test_replay_gives_stage2_the_answered_graph_folder(main_module, monkeypatch, tmp_path):
    """The replay config of a run answered second_analysis for aa01, run again without a terminal: same folder."""
    terminal = _terminal(monkeypatch)
    answer_last_named(monkeypatch, terminal, {"aa01": SECOND})
    subjects, config = _tree(main_module, tmp_path)
    assert_keeps(stage2_folders(*_run_stages(main_module, monkeypatch, config), tmp_path, subjects), "aa01", SECOND)
    replay = replay_file(tmp_path)
    _drop_stub_skeleton_folders(subjects)

    _batch(monkeypatch)
    status, argv = _run_stages(main_module, monkeypatch, None, "--config", str(replay))
    assert_keeps(stage2_folders(status, argv, tmp_path, subjects, REPLAY_OUTPUT), "aa01", SECOND)


def test_two_graph_folder_answer_is_asked_again(main_module, monkeypatch, tmp_path):
    """An answer naming both graph folders of aa01: a second answer is read."""
    both = ", ".join(subject_relative(folder) for folder in TWO_ANALYSES)
    terminal = _terminal(monkeypatch, both, SECOND)
    _run_stages(main_module, monkeypatch, _tree(main_module, tmp_path)[1])
    assert terminal.stdin.reads == 2, f"{terminal.stdin.reads} answers read after a two-folder answer"


# ====================== PATH* answers ======================


def test_star_graph_folder_answer_gives_each_holder_that_folder(main_module, monkeypatch, tmp_path):
    """aa01 answers its second_analysis folder followed by *: stage 2 keeps it for aa01 and aa02; aa03 keeps its own
    answer."""
    terminal = _terminal(monkeypatch)
    answer_last_named(monkeypatch, terminal, STAR_ANSWERS)
    subjects, config = _tree(main_module, tmp_path, STAR_TREE)
    kept = stage2_folders(*_run_stages(main_module, monkeypatch, config), tmp_path, subjects)
    for subject, folder in STAR_KEPT.items():
        assert_keeps(kept, subject, folder)


def test_star_graph_folder_answer_skips_prompts_of_holders(main_module, monkeypatch, tmp_path):
    """After SECOND* at aa01's prompt, aa02 (holds SECOND) gets no graph folder prompt; aa03 (lacks it) is asked."""
    terminal = _terminal(monkeypatch)
    prompts, asked = answer_last_named(monkeypatch, terminal, STAR_ANSWERS)
    _run_stages(main_module, monkeypatch, _tree(main_module, tmp_path, STAR_TREE)[1])
    assert asked == ["aa01", "aa03"], f"subject folders asked: {asked}; prompts {prompts!r}"


# ====================== A kept labelling set of more than one graph of one hemisphere ======================


def test_shared_label_folders_get_a_graph_folder_prompt(main_module, monkeypatch, tmp_path):
    """aa01 holds 0_auto and deepcnn_session_auto (one labelling set, auto): one graph folder prompt naming aa01 and
    listing both folders."""
    terminal = _terminal(monkeypatch)
    prompts, asked = answer_last_named(monkeypatch, terminal, {"aa01": subject_relative(SHARED_LABEL[1])})
    _run_stages(main_module, monkeypatch, _tree(main_module, tmp_path, {"aa01": SHARED_LABEL})[1])
    assert asked == ["aa01"], f"subject folders asked: {asked}; prompts {prompts!r}"
    for folder in SHARED_LABEL:
        assert subject_relative(folder) in prompts[0], f"the prompt lacks {subject_relative(folder)}: {prompts!r}"


def test_kept_labelling_set_of_two_graphs_gets_a_graph_folder_prompt(main_module, monkeypatch, tmp_path):
    """--graph-label auto keeps for aa01 the labelling set auto, of two graphs per hemisphere: a graph folder prompt
    naming aa01 and listing its deepcnn_session_auto folder."""
    terminal = _terminal(monkeypatch)
    prompts, asked = answer_last_named(monkeypatch, terminal, {"aa01": subject_relative(SHARED_LABEL[1])})
    folders = (*SHARED_LABEL, f"{FIRST_ANALYSIS}/{FOLDS}/default_session_manual")
    config = _tree(main_module, tmp_path, {"aa01": folders})[1]
    _run_stages(main_module, monkeypatch, config, GRAPH_LABEL_OPTION, "auto")
    assert asked == ["aa01"], f"subject folders asked: {asked}; prompts {prompts!r}"
    assert subject_relative(SHARED_LABEL[1]) in prompts[0], f"no graph folder prompt: {prompts!r}"
