"""main.py on a terminal on subject folders holding graphs of more than one labelling set (interactive choice).

TASK-ARGDISC-BDRABCZUK-62ACD28D4BFD (user decision 2026-11-30 14:08 under the user rule 13:35 "If there are choices
make them interractive", REQ-ARGDISC-BDRABCZUK-71E60394075A; user answers 2026-12-02 11:44 and 12:02). Interactive
mode asks one graph label prompt per undecided subject folder, Task B style (TASK-ARGDISC-BDRABCZUK-1975F8F58041),
listing its labelling sets in natural order. A labelling set is named by its label, the text after the last underscore
of the name of the folder holding its graphs (default_session_auto -> auto, default_session_v2 -> v2).

- REQ-ARGDISC-BDRABCZUK-7547A4603475 (label answer 12:02): the graphs of one label make one labelling set named by that
  label; any label counts (v2 is listed); two folders ending with _auto make one labelling set, auto.
- REQ-ARGDISC-BDRABCZUK-E971613A715A (supersedes 6E8A2ECE5600, Q2): one graph label prompt per subject folder of more
  than one labelling set undecided after the --scan-choices lines and --graph-label values, naming that subject folder.
- REQ-ARGDISC-BDRABCZUK-873338AFB156: the prompt of a subject folder lists exactly its labelling sets.
- REQ-ARGDISC-BDRABCZUK-DC80604342E1: the labelling set names in natural order (v2 before v10).
- REQ-ARGDISC-BDRABCZUK-AF2DC0DAEC9C (supersedes 214B67B1B9B5): the answer of a subject folder gives stage 2 the
  graphs of that labelling set alone for that subject folder.
- REQ-ARGDISC-BDRABCZUK-7A6DAD45C294 (Q5): an answer naming two labelling sets is refused and asked again.
- REQ-INPUTKIND-BDRABCZUK-AA5D3C7E5BA1 (reused, any prompt): an unlisted answer stops with exit status 1.
- REQ-INPUTKIND-BDRABCZUK-36999DA2A2A8 (reused, any prompt): end of input at the prompt stops with exit status 1.

Requirement ids are the roots. Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts).
Trees: names only.
"""

import re

import pytest

from tests.acquisition_choice_fixtures import answer_by_subject
from tests.graph_choice_fixtures import (
    FIRST_ANALYSIS,
    FOLDS,
    GRAPH_LABEL_OPTION,
    answer_last_named,
    assert_keeps,
    discovery_config,
    graph_folders_tree,
    label_folder,
    labelled_tree,
    stage2_folders,
    subject_relative,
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

TWO_SETS = {"aa01": ("auto", "manual"), "aa02": ("auto",)}
BOTH_TWO_SETS = {"aa01": ("auto", "manual"), "aa02": ("auto", "manual")}
DIFFERENT_PICKS = {"aa01": "manual", "aa02": "auto"}
SEPARATE_SETS = {"aa01": ("auto", "expert"), "aa02": ("v5", "manual")}
# aa01's graph folders: two of label auto (one labelling set, auto) and one of label manual.
SHARED_SUFFIX = (
    f"{FIRST_ANALYSIS}/{FOLDS}/0_auto",
    f"{FIRST_ANALYSIS}/{FOLDS}/deepcnn_session_auto",
    label_folder("manual"),
)


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _two_sets_config(main_module, tmp_path, tree=None, stop: bool = False):
    make = _stop_config if stop else _config
    subjects = labelled_tree(tmp_path / "subjects", tree or TWO_SETS)
    return discovery_config(make(main_module, tmp_path, subjects))


def _names_word(text: str, name: str) -> bool:
    """Whether ``text`` holds ``name`` as a whole word (auto is not read inside default_session_auto or 0_auto)."""
    return re.search(rf"(?<![\w./]){re.escape(name)}(?![\w./])", text) is not None


def _prompt_naming(prompts: list[str], subject: str) -> str:
    """The one prompt that names ``subject``; fails unless exactly one does."""
    naming = [prompt for prompt in prompts if subject in prompt]
    assert len(naming) == 1, f"{len(naming)} prompts name {subject}: {prompts!r}"
    return naming[0]


def test_label_prompt_lists_each_labelling_set(main_module, monkeypatch, tmp_path):
    """aa01 holds labels auto and manual on a terminal: one answer read, after a prompt naming both labels."""
    terminal = _terminal(monkeypatch, "auto")
    _run_stages(main_module, monkeypatch, _two_sets_config(main_module, tmp_path))
    assert terminal.stdin.reads, "no answer was read on a terminal for two labelling sets in one subject folder"
    for name in TWO_SETS["aa01"]:
        assert _names_word(terminal.written(), name), f"prompt lacks {name!r}: {terminal.written()!r}"


def test_label_prompt_lists_any_label_suffix(main_module, monkeypatch, tmp_path):
    """aa01 holds default_session_auto and default_session_v2: the prompt lists v2, a label other than auto or
    manual."""
    terminal = _terminal(monkeypatch, "auto")
    _run_stages(main_module, monkeypatch, _two_sets_config(main_module, tmp_path, {"aa01": ("auto", "v2")}))
    assert terminal.stdin.reads, "no answer was read on a terminal for labels auto and v2 in one subject folder"
    assert _names_word(terminal.written(), "v2"), f"prompt lacks the label v2: {terminal.written()!r}"


def test_folders_sharing_a_suffix_are_one_labelling_set(main_module, monkeypatch, tmp_path):
    """aa01 holds 0_auto, deepcnn_session_auto and default_session_manual: its graph label prompt lists exactly auto and
    manual, no folder name."""
    terminal = _terminal(monkeypatch)
    prompts, _asked = answer_last_named(monkeypatch, terminal, {"aa01": "manual"})
    subjects = graph_folders_tree(tmp_path / "subjects", {"aa01": SHARED_SUFFIX})
    _run_stages(main_module, monkeypatch, discovery_config(_config(main_module, tmp_path, subjects)))
    prompt = _prompt_naming(prompts, "aa01")
    candidates = ("auto", "manual", "0_auto", "deepcnn_session_auto", "default_session_manual")
    listed = {name for name in candidates if _names_word(prompt, name)}
    assert listed == {"auto", "manual"}, f"the graph label prompt of aa01 lists {sorted(listed)}: {prompt!r}"


def test_one_label_prompt_per_subject_folder(main_module, monkeypatch, tmp_path):
    """aa01 and aa02 each hold two labelling sets: two answers read, each after a prompt naming one subject folder."""
    terminal = _terminal(monkeypatch)
    prompts = answer_by_subject(monkeypatch, terminal, DIFFERENT_PICKS)
    _run_stages(main_module, monkeypatch, _two_sets_config(main_module, tmp_path, BOTH_TWO_SETS))
    assert terminal.stdin.reads == 2, f"{terminal.stdin.reads} answers read for two subject folders: {prompts!r}"
    for subject in DIFFERENT_PICKS:
        _prompt_naming(prompts, subject)


def test_label_prompt_lists_that_subject_folders_sets(main_module, monkeypatch, tmp_path):
    """The prompt of a subject folder names its own labelling sets and no labelling set of the other one."""
    terminal = _terminal(monkeypatch)
    prompts = answer_by_subject(monkeypatch, terminal, {"aa01": "auto", "aa02": "v5"})
    _run_stages(main_module, monkeypatch, _two_sets_config(main_module, tmp_path, SEPARATE_SETS))
    every_set = {name for names in SEPARATE_SETS.values() for name in names}
    for subject, sets in SEPARATE_SETS.items():
        prompt = _prompt_naming(prompts, subject)
        listed = {name for name in every_set if _names_word(prompt, name)}
        assert listed == set(sets), f"the prompt of {subject} lists {sorted(listed)}, expected {sorted(sets)}"


def test_given_graph_label_asks_nothing(main_module, monkeypatch, tmp_path):
    """--graph-label auto on a terminal: no answer read, stage 2 runs."""
    terminal = _terminal(monkeypatch)
    config = _two_sets_config(main_module, tmp_path)
    status, argv = _run_stages(main_module, monkeypatch, config, GRAPH_LABEL_OPTION, "auto")
    assert terminal.stdin.reads == 0, f"an answer was read although {GRAPH_LABEL_OPTION} was given"
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"


def test_label_prompt_lists_in_natural_order(main_module, monkeypatch, tmp_path):
    """v2 comes before v10 in the prompt (runs of digits compared as numbers)."""
    terminal = _terminal(monkeypatch, "v2")
    _run_stages(main_module, monkeypatch, _two_sets_config(main_module, tmp_path, {"aa01": ("v10", "v2")}))
    written = terminal.written()
    second, tenth = (re.search(rf"(?<![\w./]){name}(?![\w./])", written) for name in ("v2", "v10"))
    assert second and tenth, f"prompt lacks v2 or v10: {written!r}"
    assert second.start() < tenth.start(), f"v10 is listed before v2: {written!r}"


def test_label_answer_gives_stage2_that_set_alone(main_module, monkeypatch, tmp_path):
    """aa01 answers manual and aa02 answers auto in one run: stage 2 keeps each answer's graphs."""
    terminal = _terminal(monkeypatch)
    answer_by_subject(monkeypatch, terminal, DIFFERENT_PICKS)
    config = _two_sets_config(main_module, tmp_path, BOTH_TWO_SETS)
    kept = stage2_folders(*_run_stages(main_module, monkeypatch, config), tmp_path, tmp_path / "subjects")
    for subject, label in DIFFERENT_PICKS.items():
        assert_keeps(kept, subject, subject_relative(label_folder(label)))


def test_two_label_answer_is_asked_again(main_module, monkeypatch, tmp_path):
    """The answer "auto, manual" names two labelling sets of aa01: a second answer is read."""
    terminal = _terminal(monkeypatch, "auto, manual", "auto")
    _run_stages(main_module, monkeypatch, _two_sets_config(main_module, tmp_path))
    assert terminal.stdin.reads == 2, f"{terminal.stdin.reads} answers read after a two-set answer"


def test_unlisted_label_answer_exit_1(main_module, monkeypatch, tmp_path):
    """An answer naming expert, which the prompt did not list: exit status 1 before any stage."""
    _terminal(monkeypatch, "expert")
    _assert_stopped(*_run_stages(main_module, monkeypatch, _two_sets_config(main_module, tmp_path, stop=True)))


def test_end_of_input_at_label_prompt_exit_1(main_module, monkeypatch, tmp_path):
    """Standard input ends before an answer: exit status 1 before any stage."""
    _terminal(monkeypatch)
    _assert_stopped(*_run_stages(main_module, monkeypatch, _two_sets_config(main_module, tmp_path, stop=True)))
