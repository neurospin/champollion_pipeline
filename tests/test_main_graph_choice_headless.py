"""main.py without a terminal on graph choices: labelling sets, and several graphs of one hemisphere (headless choice).

TASK-ARGDISC-BDRABCZUK-62ACD28D4BFD (user decision 2026-11-30 14:08 under the user rule 13:35 "If there are choices
make them interractive", REQ-ARGDISC-BDRABCZUK-71E60394075A; user answers 2026-12-02 11:44, 12:02). Without a
terminal the run takes the --graph-label values or the --scan-choices lines, or stops with exit status 2 before any
stage, naming the candidates; it never keeps the first candidate silently.

- REQ-ARGDISC-BDRABCZUK-7547A4603475 (label answer 12:02): the text after the last underscore of a graph's folder
  name is its label, any label counts (v2); a graph in a folder without an underscore (folds/3.1) is in no labelling
  set.
- REQ-ARGDISC-BDRABCZUK-F22203D91909 (supersedes B111106668FE, Q2): a subject folder holding more than one labelling
  set and undecided after the --scan-choices lines and the --graph-label values: exit status 2 before any stage.
- REQ-ARGDISC-BDRABCZUK-AD1D5289DE4C: that stop logs an ERROR naming each labelling set and --graph-label.
- REQ-ARGDISC-BDRABCZUK-7FA367687773 (headless several graphs stop): stage 2 would keep only the first of more than
  one graph of one hemisphere of one scan: exit status 2 before any stage.
- REQ-ARGDISC-BDRABCZUK-2D7A2B84687A (supersedes 33144AF5594C, Q3): that stop logs an ERROR naming each of those
  graphs, relative to the stage 2 input folder, and the graph_folder column.
- REQ-ARGDISC-BDRABCZUK-407D01D33C59 (label answer 12:02): the labelling set kept for a subject folder holds more than
  one graph of one hemisphere of one scan (two folders of label auto), no graph_folder value: exit status 2.

Requirement ids are the roots.

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only.
"""

import re

import pytest

from tests.classic_acquisition_fixtures import _add_scan
from tests.graph_choice_fixtures import (
    ACQUISITION,
    FIRST_ANALYSIS,
    FOLDS,
    GRAPH_FOLDER_COLUMN,
    GRAPH_LABEL_OPTION,
    SECOND_ANALYSIS,
    discovery_config,
    graph_folders_tree,
    graph_path,
    labelled_tree,
)
from tests.main_input_autodetect_harness import (
    BATCH_CASES,
    STAGE2,
    _assert_error_contains,
    _assert_stopped,
    _batch,
    _config,
    _error_messages,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _streams,
)

pytestmark = pytest.mark.unit  # noqa: V107

TWO_SETS = {"aa01": ("auto", "manual"), "aa02": ("auto",)}
ONE_SET_EACH = {"aa01": ("auto",), "aa02": ("manual",)}
# v2 is neither auto nor manual: a labelling set all the same (user answer 2026-12-02 12:02)
ANY_SUFFIX = {"aa01": ("auto", "v2"), "aa02": ("auto",)}
# 0_auto and deepcnn_session_auto share the label auto: one labelling set of two graphs per hemisphere
SHARED_LABEL = (f"{FIRST_ANALYSIS}/{FOLDS}/0_auto", f"{FIRST_ANALYSIS}/{FOLDS}/deepcnn_session_auto")
TWO_ANALYSES = (f"{FIRST_ANALYSIS}/{FOLDS}/0_auto", f"{SECOND_ANALYSIS}/{FOLDS}/0_auto")
TWO_GRAPHS = {"aa01": TWO_ANALYSES, "aa02": (TWO_ANALYSES[0],)}
ONE_GRAPH_EACH = {"aa01": (TWO_ANALYSES[0],), "aa02": (TWO_ANALYSES[1],)}


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _names_word(text: str, name: str) -> bool:
    """Whether ``text`` holds ``name`` as a whole word (auto is not read inside default_session_auto or 0_auto)."""
    return re.search(rf"(?<![\w./]){re.escape(name)}(?![\w./])", text) is not None


# ====================== Labelling sets ======================


@BATCH_CASES
def test_several_labelling_sets_in_batch_exit_2(main_module, monkeypatch, tmp_path, ttys):
    """aa01 holds labels auto and manual, no --graph-label, no terminal: exit status 2 before any stage."""
    _streams(monkeypatch, *ttys)
    config = discovery_config(_stop_config(main_module, tmp_path, labelled_tree(tmp_path / "subjects", TWO_SETS)))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config), expected=2)


@BATCH_CASES
def test_any_label_suffix_in_batch_exit_2(main_module, monkeypatch, tmp_path, ttys):
    """aa01 holds labels auto and v2 (a label other than auto or manual), no terminal: exit status 2."""
    _streams(monkeypatch, *ttys)
    config = discovery_config(_stop_config(main_module, tmp_path, labelled_tree(tmp_path / "subjects", ANY_SUFFIX)))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config), expected=2)


def test_unlabelled_graph_beside_one_set_in_batch_runs_stage2(main_module, monkeypatch, tmp_path):
    """aa01 holds auto graphs and graphs in folds/3.1 (no underscore): one labelling set, no choice: stage 2 runs."""
    _batch(monkeypatch)
    subjects = labelled_tree(tmp_path / "subjects", {"aa01": ("auto",)})
    _add_scan(subjects, "aa01", ACQUISITION, graph_folder=f"{FIRST_ANALYSIS}/{FOLDS}")
    status, argv = _run_stages(main_module, monkeypatch, discovery_config(_config(main_module, tmp_path, subjects)))
    assert STAGE2 in argv, f"stage 2 did not run beside an unlabelled graph (exit status {status})"


def test_graph_label_held_by_no_set_in_batch_exit_2(main_module, monkeypatch, tmp_path):
    """--graph-label expert, which aa01 does not hold beside its two labelling sets: aa01 stays undecided, exit 2."""
    _batch(monkeypatch)
    config = discovery_config(_stop_config(main_module, tmp_path, labelled_tree(tmp_path / "subjects", TWO_SETS)))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config, GRAPH_LABEL_OPTION, "expert"), expected=2)


def test_graph_label_in_batch_runs_stage2(main_module, monkeypatch, tmp_path):
    """--graph-label auto makes the choice: the run goes on to stage 2."""
    _batch(monkeypatch)
    config = discovery_config(_config(main_module, tmp_path, labelled_tree(tmp_path / "subjects", TWO_SETS)))
    status, argv = _run_stages(main_module, monkeypatch, config, GRAPH_LABEL_OPTION, "auto")
    assert STAGE2 in argv, f"stage 2 did not run with {GRAPH_LABEL_OPTION} auto (exit status {status})"


def test_one_labelling_set_per_subject_in_batch_runs_stage2(main_module, monkeypatch, tmp_path):
    """One labelling set per subject folder, though two in the input, leaves nothing to choose: stage 2 runs."""
    _batch(monkeypatch)
    config = discovery_config(_config(main_module, tmp_path, labelled_tree(tmp_path / "subjects", ONE_SET_EACH)))
    status, argv = _run_stages(main_module, monkeypatch, config)
    assert STAGE2 in argv, f"stage 2 did not run with one labelling set per subject folder (exit status {status})"


def test_batch_error_names_labelling_sets_and_graph_label_option(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """The stop's ERROR record names the labels auto and manual and the --graph-label option."""
    _batch(monkeypatch)
    config = discovery_config(_stop_config(main_module, tmp_path, labelled_tree(tmp_path / "subjects", TWO_SETS)))
    _run_stages(main_module, monkeypatch, config)
    messages = _error_messages(pipeline_caplog)
    assert any(
        all(_names_word(message, text) for text in ("auto", "manual")) and GRAPH_LABEL_OPTION in message
        for message in messages
    ), f"no ERROR record naming the labels auto and manual and {GRAPH_LABEL_OPTION}: {messages}"


# ====================== Several graphs of one hemisphere ======================


@BATCH_CASES
def test_several_graphs_of_a_hemisphere_in_batch_exit_2(main_module, monkeypatch, tmp_path, ttys):
    """aa01 holds 0_auto graphs in two analysis folders of one acquisition, no terminal: exit status 2, no stage."""
    _streams(monkeypatch, *ttys)
    subjects = graph_folders_tree(tmp_path / "subjects", TWO_GRAPHS)
    config = discovery_config(_stop_config(main_module, tmp_path, subjects))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config), expected=2)


def test_one_graph_per_hemisphere_in_batch_runs_stage2(main_module, monkeypatch, tmp_path):
    """One graph per hemisphere of each scan leaves nothing to choose: the run goes on to stage 2."""
    _batch(monkeypatch)
    config = discovery_config(_config(main_module, tmp_path, graph_folders_tree(tmp_path / "subjects", ONE_GRAPH_EACH)))
    status, argv = _run_stages(main_module, monkeypatch, config)
    assert STAGE2 in argv, f"stage 2 did not run with one graph per hemisphere (exit status {status})"


def test_batch_error_names_each_graph_of_the_hemisphere(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """The stop's ERROR record names both left graphs of aa01, relative to the subjects folder, and graph_folder."""
    _batch(monkeypatch)
    subjects = graph_folders_tree(tmp_path / "subjects", TWO_GRAPHS)
    config = discovery_config(_stop_config(main_module, tmp_path, subjects))
    _run_stages(main_module, monkeypatch, config)
    graphs = (graph_path("aa01", folder, "L") for folder in TWO_ANALYSES)
    _assert_error_contains(pipeline_caplog, *graphs, GRAPH_FOLDER_COLUMN)


# ====================== A kept labelling set of several graphs of one hemisphere ======================


@BATCH_CASES
def test_shared_label_folders_in_batch_exit_2(main_module, monkeypatch, tmp_path, ttys):
    """aa01 holds 0_auto and deepcnn_session_auto (one labelling set, auto, two graphs per hemisphere), no terminal:
    exit status 2 before any stage."""
    _streams(monkeypatch, *ttys)
    subjects = graph_folders_tree(tmp_path / "subjects", {"aa01": SHARED_LABEL, "aa02": (SHARED_LABEL[0],)})
    config = discovery_config(_stop_config(main_module, tmp_path, subjects))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config), expected=2)


def test_graph_label_set_of_two_graphs_in_batch_exit_2(main_module, monkeypatch, tmp_path):
    """--graph-label auto keeps for aa01 the labelling set auto, of two graphs per hemisphere: exit status 2."""
    _batch(monkeypatch)
    folders = (*SHARED_LABEL, f"{FIRST_ANALYSIS}/{FOLDS}/default_session_manual")
    subjects = graph_folders_tree(tmp_path / "subjects", {"aa01": folders})
    config = discovery_config(_stop_config(main_module, tmp_path, subjects))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config, GRAPH_LABEL_OPTION, "auto"), expected=2)
