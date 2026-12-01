"""main.py on a terminal asks one acquisition prompt per subject folder; each answer reaches stage 2 for that folder.

TASK-ARGDISC-BDRABCZUK-1975F8F58041, user decision 2026-11-30 15:08 (Q1 "One prompt per subject"): each classic subject
folder with two or more matching acquisition folders gets its own prompt, listing that subject folder's matches, and
different subject folders may pick different acquisitions in one run (aa01 -> 3TV11, aa02 -> 3TV10). --session filters
first. A replayed run makes the same choice.

- REQ-ARGDISC-BDRABCZUK-90F8C788505F (stakeholder): a different acquisition folder per subject folder in one run.
- REQ-ARGDISC-BDRABCZUK-7EB49065C90A (supersedes 27E49717BCC2, CE10FFFC565A): one acquisition prompt per subject folder
  left with more than one acquisition folder, naming that subject folder.
- REQ-ARGDISC-BDRABCZUK-DADA0ADF7D25: that prompt lists exactly the acquisition folders --session keeps in that folder.
- REQ-ARGDISC-BDRABCZUK-CBA25598CBE9 (supersedes 807519FDE4EC, E2D5C6128283): the answer of a subject folder gives
  stage 2 that acquisition folder alone for that subject folder.
- REQ-ARGDISC-BDRABCZUK-0A10F0BD69AC: the replay config gives a replayed run's stage 2 the answered acquisitions.

Stage 2 is read through the real run_cortical_tiles on the argv main.py built (tests/acquisition_choice_fixtures.py).
Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only, laid by
tests/classic_acquisition_fixtures.py; subject ids are made up.
"""

import pytest

from tests.acquisition_choice_fixtures import (
    MAIN_GRAPH_FOLDER,
    SESSION_OPTION,
    answer_by_subject,
    classic_tree,
    graph_folders,
    replay_file,
    stage2_graphs_map,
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

# Both subject folders hold the same two visits: one --session value cannot pick 3TV11 for aa01 and 3TV10 for aa02.
SAME_VISITS = {"aa01": ("3TV10", "3TV11"), "aa02": ("3TV10", "3TV11")}
DIFFERENT_PICKS = {"aa01": "3TV11", "aa02": "3TV10"}
SEPARATE_VISITS = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV2", "3TV3")}
# --session 3TV1 equals no folder name: it keeps 3TV10 and 3TV11 of aa01 and leaves 3TV2 out.
WITH_LEFT_OUT = {"aa01": ("3TV10", "3TV11", "3TV2"), "aa02": ("3TV10", "3TV2")}
ACQUISITION_DEPTH = 2  # <subject>/t1mri/<acquisition>


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _stage2_acquisitions(status, argv, tmp_path, subjects) -> set[tuple[str, str]]:
    """(subject folder, acquisition folder) of each graph stage 2 keeps; fails when stage 2 did not run."""
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"
    graphs = stage2_graphs_map(argv[STAGE2], tmp_path / "stage2")
    return graph_folders(graphs, subjects, ACQUISITION_DEPTH)


def _prompt_naming(prompts: list[str], subject: str) -> str:
    """The one prompt that names ``subject``; fails unless exactly one does."""
    naming = [prompt for prompt in prompts if subject in prompt]
    assert len(naming) == 1, f"{len(naming)} prompts name {subject}: {prompts!r}"
    return naming[0]


def test_one_prompt_per_subject_folder(main_module, monkeypatch, tmp_path):
    """aa01 and aa02 each hold two acquisition folders: two answers read, each after a prompt naming one subject."""
    terminal = _terminal(monkeypatch)
    prompts = answer_by_subject(monkeypatch, terminal, DIFFERENT_PICKS)
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "s", SAME_VISITS))
    _run_stages(main_module, monkeypatch, config)
    assert terminal.stdin.reads == 2, f"{terminal.stdin.reads} answers read for two subject folders: {prompts!r}"
    for subject in DIFFERENT_PICKS:
        _prompt_naming(prompts, subject)


@pytest.mark.parametrize(
    ("tree", "session_args", "expected"),
    [
        (SEPARATE_VISITS, (), {"aa01": {"3TV0", "3TV1"}, "aa02": {"3TV2", "3TV3"}}),
        (WITH_LEFT_OUT, (SESSION_OPTION, "3TV1"), {"aa01": {"3TV10", "3TV11"}}),
    ],
    ids=["no_session", "session_3TV1"],
)
def test_prompt_lists_that_subject_folders_kept_acquisitions(  # noqa: PLR0913 - pytest fixtures and parameters
    main_module, monkeypatch, tmp_path, tree, session_args, expected
):
    """The prompt of a subject folder names its kept acquisition folders and no other acquisition folder name."""
    terminal = _terminal(monkeypatch)
    answers = {subject: sorted(names)[0] for subject, names in expected.items()}
    prompts = answer_by_subject(monkeypatch, terminal, answers)
    _run_stages(
        main_module, monkeypatch, _config(main_module, tmp_path, classic_tree(tmp_path / "s", tree)), *session_args
    )
    every_name = {name for names in tree.values() for name in names}
    for subject, kept in expected.items():
        prompt = _prompt_naming(prompts, subject)
        listed = {name for name in every_name if _names_folder(prompt, name)}
        assert listed == kept, f"the prompt of {subject} lists {sorted(listed)}, expected {sorted(kept)}: {prompt!r}"


def _names_folder(text: str, name: str) -> bool:
    """Whether ``text`` holds ``name`` as a whole word (3TV1 is not read inside 3TV10)."""
    return any(word.strip(".,:;()[]'\"*") == name for word in text.split())


def test_different_answers_per_subject_feed_stage2(main_module, monkeypatch, tmp_path):
    """aa01 answers 3TV11 and aa02 answers 3TV10 in one run: stage 2 keeps exactly those two acquisition folders."""
    terminal = _terminal(monkeypatch)
    answer_by_subject(monkeypatch, terminal, DIFFERENT_PICKS)
    subjects = classic_tree(tmp_path / "s", SAME_VISITS, MAIN_GRAPH_FOLDER)
    status, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, subjects))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == set(DIFFERENT_PICKS.items()), f"stage 2 keeps {sorted(kept)}"


def test_replay_gives_stage2_the_answered_acquisitions(main_module, monkeypatch, tmp_path):
    """The replay config of the answered run, run again without a terminal: stage 2 keeps the same two folders."""
    terminal = _terminal(monkeypatch)
    answer_by_subject(monkeypatch, terminal, DIFFERENT_PICKS)
    subjects = classic_tree(tmp_path / "s", SAME_VISITS, MAIN_GRAPH_FOLDER)
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config)
    assert STAGE2 in argv, f"the answered run did not reach stage 2 (exit status {status})"
    replay = replay_file(tmp_path)

    _batch(monkeypatch)
    status, argv = _run_stages(main_module, monkeypatch, None, "--config", str(replay))
    kept = _stage2_acquisitions(status, argv, tmp_path, subjects)
    assert kept == set(DIFFERENT_PICKS.items()), f"the replayed stage 2 keeps {sorted(kept)}"
