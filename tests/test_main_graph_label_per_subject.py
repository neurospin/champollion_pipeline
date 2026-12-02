"""main.py chooses the labelling set per subject folder: NAME* answers, repeated --graph-label, the graph_label column.

TASK-ARGDISC-BDRABCZUK-62ACD28D4BFD, user answer 2026-12-02 11:44 (Q2): "per subject folder, Task B style: NAME*
answers; a repeatable --graph-label, in priority order (action="extend", as --acquisition-default); a new graph_label
column in --scan-choices; the answer reaches stage 2 and the replay config."

- REQ-ARGDISC-BDRABCZUK-5F6DE2659CCE: an answer NAME* gives stage 2 NAME for each later undecided subject folder
  holding it.
- REQ-ARGDISC-BDRABCZUK-D1299ABC9D66: after NAME*, no prompt for a later subject folder holding NAME.
- REQ-ARGDISC-BDRABCZUK-009304B64766: repeated --graph-label values give each subject folder the first labelling set
  it holds, in --graph-label order.
- REQ-ARGDISC-BDRABCZUK-C23FCF336A03: a --scan-choices graph_label value gives stage 2 that labelling set alone for its
  subject folder; the line wins over --graph-label.
- REQ-ARGDISC-BDRABCZUK-38B5B5B52606: the replay config gives a replayed run's stage 2 the answered labelling sets.
- REQ-ARGDISC-BDRABCZUK-05C5404A77A7: the --scan-choices help names the graph_label and graph_folder columns.
- REQ-ARGDISC-BDRABCZUK-99366368EB58: the --graph-label help states the first-held-name rule.
- REQ-ARGDISC-BDRABCZUK-D843124A70B6 (user answer 2026-12-02 12:25, Q4): labelling sets are counted after the
  acquisition choice and the --session, --run and --analysis filters.

Labelling sets are named by their label, the text after the last underscore of the graph folder name (user answer
2026-12-02 12:02: default_session_auto -> auto, default_session_v2 -> v2). Requirement ids are the roots.

Stage 2 is read through the real run_cortical_tiles on the argv main.py built (tests/graph_choice_fixtures.py).
Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only.
"""

import re

import pytest

from tests.acquisition_choice_fixtures import replay_file
from tests.classic_acquisition_fixtures import _add_scan
from tests.graph_choice_fixtures import (
    ACQUISITION,
    GRAPH_FOLDER_COLUMN,
    GRAPH_LABEL_COLUMN,
    GRAPH_LABEL_OPTION,
    REPLAY_OUTPUT,
    SCAN_CHOICES_OPTION,
    answer_last_named,
    assert_keeps,
    choices_file,
    discovery_config,
    label_folder,
    labelled_tree,
    stage2_folders,
    subject_relative,
)
from tests.main_input_autodetect_harness import _batch, _config, _main_module_under_test, _run_stages, _terminal
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture
from tests.test_main_acquisition_choice_default import _help_entry

pytestmark = pytest.mark.unit  # noqa: V107

BOTH_TWO_SETS = {"aa01": ("auto", "manual"), "aa02": ("auto", "manual")}
DIFFERENT_PICKS = {"aa01": "manual", "aa02": "auto"}
# aa01 answers auto*: aa02 holds auto and is given it unasked; aa03 lacks auto and is asked (v5).
STAR_TREE = {"aa01": ("auto", "manual"), "aa02": ("auto", "v5"), "aa03": ("v5", "expert")}
STAR_ANSWERS = {"aa01": "auto*", "aa02": "v5", "aa03": "v5"}
STAR_KEPT = {"aa01": "auto", "aa02": "auto", "aa03": "v5"}
# --graph-label v2 --graph-label auto: aa01 and aa02 hold v2, aa03 holds auto alone of the two.
PRIORITY_TREE = {"aa01": ("auto", "v2"), "aa02": ("v2", "v5"), "aa03": ("auto", "v5")}
PRIORITY_ARGS = (GRAPH_LABEL_OPTION, "v2", GRAPH_LABEL_OPTION, "auto")
PRIORITY_KEPT = {"aa01": "v2", "aa02": "v2", "aa03": "auto"}
OTHER_ACQUISITION = "3TV1"  # aa01 holds auto in ACQUISITION (3TV0) and manual in 3TV1


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _labelled(main_module, tmp_path, tree):
    """(subjects folder, config on graph discovery) of the labelled tree ``tree``."""
    subjects = labelled_tree(tmp_path / "subjects", tree)
    return subjects, discovery_config(_config(main_module, tmp_path, subjects))


def _assert_sets(kept, expected: dict[str, str]) -> None:
    for subject, label in expected.items():
        assert_keeps(kept, subject, subject_relative(label_folder(label)))


# ====================== NAME* answers ======================


def test_star_label_answer_gives_each_holder_that_set(main_module, monkeypatch, tmp_path):
    """aa01 answers auto*: stage 2 keeps auto for aa01 and aa02; aa03 keeps its own answer v5."""
    terminal = _terminal(monkeypatch)
    answer_last_named(monkeypatch, terminal, STAR_ANSWERS)
    subjects, config = _labelled(main_module, tmp_path, STAR_TREE)
    _assert_sets(stage2_folders(*_run_stages(main_module, monkeypatch, config), tmp_path, subjects), STAR_KEPT)


def test_star_label_answer_skips_prompts_of_holders(main_module, monkeypatch, tmp_path):
    """After auto* at aa01's prompt, aa02 (holds auto) gets no prompt; aa03 (lacks it) is asked."""
    terminal = _terminal(monkeypatch)
    prompts, asked = answer_last_named(monkeypatch, terminal, STAR_ANSWERS)
    _run_stages(main_module, monkeypatch, _labelled(main_module, tmp_path, STAR_TREE)[1])
    assert asked == ["aa01", "aa03"], f"subject folders asked: {asked}; prompts {prompts!r}"


# ====================== --graph-label values ======================


def test_graph_label_values_give_first_held_set_in_order(main_module, monkeypatch, tmp_path):
    """--graph-label v2 --graph-label auto, no terminal: each subject folder keeps the first value it holds."""
    _batch(monkeypatch)
    subjects, config = _labelled(main_module, tmp_path, PRIORITY_TREE)
    status, argv = _run_stages(main_module, monkeypatch, config, *PRIORITY_ARGS)
    _assert_sets(stage2_folders(status, argv, tmp_path, subjects), PRIORITY_KEPT)


# ====================== --scan-choices graph_label column ======================


def test_scan_choices_graph_label_gives_stage2_that_set(main_module, monkeypatch, tmp_path):
    """graph_label lines aa01 -> manual and aa02 -> auto, no terminal: stage 2 keeps those sets."""
    _batch(monkeypatch)
    subjects, config = _labelled(main_module, tmp_path, BOTH_TWO_SETS)
    rows = {subject: {GRAPH_LABEL_COLUMN: name} for subject, name in DIFFERENT_PICKS.items()}
    table = choices_file(tmp_path / "choices.tsv", rows)
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(table))
    _assert_sets(stage2_folders(status, argv, tmp_path, subjects), DIFFERENT_PICKS)


def test_scan_choices_graph_label_wins_over_graph_label_option(main_module, monkeypatch, tmp_path):
    """Line aa01 -> manual beside --graph-label auto: aa01 keeps the line's set, aa02 the option's."""
    _batch(monkeypatch)
    subjects, config = _labelled(main_module, tmp_path, BOTH_TWO_SETS)
    table = choices_file(tmp_path / "choices.tsv", {"aa01": {GRAPH_LABEL_COLUMN: "manual"}})
    args = (SCAN_CHOICES_OPTION, str(table), GRAPH_LABEL_OPTION, "auto")
    status, argv = _run_stages(main_module, monkeypatch, config, *args)
    _assert_sets(stage2_folders(status, argv, tmp_path, subjects), DIFFERENT_PICKS)


# ====================== Labelling sets counted after the acquisition choice ======================


@pytest.mark.parametrize(
    "case", [("scan_choices", ACQUISITION, "auto"), ("session", OTHER_ACQUISITION, "manual")], ids=lambda c: c[0]
)
def test_labelling_sets_counted_after_the_acquisition_choice(main_module, monkeypatch, tmp_path, case):
    """aa01 holds auto in 3TV0 and manual in 3TV1, no terminal, no --graph-label. A --scan-choices line (3TV0) or
    --session 3TV1 leaves one labelling set: no stop, stage 2 keeps that set's graphs."""
    narrowing, kept_acquisition, kept_label = case
    _batch(monkeypatch)
    subjects = tmp_path / "subjects"
    _add_scan(subjects, "aa01", ACQUISITION, graph_folder=label_folder("auto"))
    _add_scan(subjects, "aa01", OTHER_ACQUISITION, graph_folder=label_folder("manual"))
    config = discovery_config(_config(main_module, tmp_path, subjects))
    if narrowing == "scan_choices":
        args = (SCAN_CHOICES_OPTION, str(choices_file(tmp_path / "choices.tsv", {"aa01": {}})))
    else:
        args = ("--session", OTHER_ACQUISITION)
    status, argv = _run_stages(main_module, monkeypatch, config, *args)
    assert status != 2, "main.py stopped with exit status 2 on labelling sets of an acquisition left out"
    kept = stage2_folders(status, argv, tmp_path, subjects)
    assert_keeps(kept, "aa01", f"t1mri/{kept_acquisition}/{label_folder(kept_label)}")


# ====================== Replay ======================


def test_replay_gives_stage2_the_answered_labelling_sets(main_module, monkeypatch, tmp_path):
    """The replay config of a run answered per subject folder, run again without a terminal: same labelling sets."""
    terminal = _terminal(monkeypatch)
    answer_last_named(monkeypatch, terminal, DIFFERENT_PICKS)
    subjects, config = _labelled(main_module, tmp_path, BOTH_TWO_SETS)
    _assert_sets(stage2_folders(*_run_stages(main_module, monkeypatch, config), tmp_path, subjects), DIFFERENT_PICKS)
    replay = replay_file(tmp_path)

    _batch(monkeypatch)
    status, argv = _run_stages(main_module, monkeypatch, None, "--config", str(replay))
    _assert_sets(stage2_folders(status, argv, tmp_path, subjects, REPLAY_OUTPUT), DIFFERENT_PICKS)


# ====================== --help ======================


def test_scan_choices_help_names_graph_columns(main_module, monkeypatch, tmp_path):
    """The --scan-choices entry of --help names the graph_label and graph_folder columns."""
    entry = _help_entry(main_module, monkeypatch, tmp_path, SCAN_CHOICES_OPTION)
    for column in (GRAPH_LABEL_COLUMN, GRAPH_FOLDER_COLUMN):
        assert column in entry, f"the {SCAN_CHOICES_OPTION} help does not name {column}: {entry!r}"


def test_graph_label_help_states_first_held_name(main_module, monkeypatch, tmp_path):
    """The --graph-label entry of --help says each subject folder takes the first given name it holds."""
    entry = _help_entry(main_module, monkeypatch, tmp_path, GRAPH_LABEL_OPTION)
    assert re.search(r"\bfirst\b", entry), f"the {GRAPH_LABEL_OPTION} help names no first-name rule: {entry!r}"
    assert "subject folder" in entry, f"the {GRAPH_LABEL_OPTION} help names no subject folder: {entry!r}"
