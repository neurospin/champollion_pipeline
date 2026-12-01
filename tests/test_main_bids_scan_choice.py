"""main.py on a terminal in BIDS mode on graph-only subject folders holding more than one session, run or analysis.

TASK-ARGDISC-BDRABCZUK-1975F8F58041, user decision 2026-11-30 14:22 ("Keep * for BIDS only"): the answer * is accepted
for BIDS sessions, runs and analyses and feeds stage 2 (BIDS mode keys crops by sub/ses/run/ana, so several scans of
one subject folder may be kept). User rule 13:35 "If there are choices make them interractive"
(REQ-ARGDISC-BDRABCZUK-71E60394075A). Without a terminal, BIDS mode keeps every scan as before.

- REQ-ARGDISC-BDRABCZUK-2CF9476A0528, -640EF5FBABA3, -29BD2DF8CE28: the session, run and analysis prompts list each
  distinct ses-, run- and ana- folder name.
- REQ-ARGDISC-BDRABCZUK-80B1B0DE0959, -E35B08A8F78B: answer * to the run or analysis prompt keeps each listed folder
  in stage 2 (the session case: tests/test_main_acquisition_choice_interactive.py::test_answer_all_feeds_stage2_session,
  REQ-ARGDISC-BDRABCZUK-5FAB0588BA2C).
- REQ-ARGDISC-BDRABCZUK-C36BBFF905D5, -5CF9D872E4A1, -7B2D54572A65: listed names answered keep those folders and
  leave out the other listed ones in stage 2 (X-1 next to X-10 also checks the exact name rule).

Stage 2 is read through the real run_cortical_tiles on the argv main.py built (tests/acquisition_choice_fixtures.py).
Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only.
"""

import pytest

from tests.acquisition_choice_fixtures import ANSWER_EVERY, bids_tree, graph_folders, stage2_graphs_map
from tests.main_input_autodetect_harness import STAGE2, _config, _main_module_under_test, _run_stages, _terminal
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

SUBJECTS = ("sub-01", "sub-02")
BASE_SCAN = ("ses-1", "run-0", "ana-0")
# entity -> (folder prefix, index in a (ses, run, ana) scan, depth below the subject folder)
ENTITIES = {"session": ("ses-", 0, 1), "run": ("run-", 1, 2), "analysis": ("ana-", 2, 3)}
ENTITY_PARAMS = pytest.mark.parametrize("entity", list(ENTITIES))


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _names(entity: str, *numbers: int) -> tuple[str, ...]:
    """Folder names of ``entity`` with ``numbers``, e.g. ses-1, ses-10."""
    prefix = ENTITIES[entity][0]
    return tuple(f"{prefix}{number}" for number in numbers)


def _tree(tmp_path, entity: str, names: tuple[str, ...]):
    """Each subject folder holds one scan per name of ``entity``, the other two entities as in BASE_SCAN."""
    index = ENTITIES[entity][1]
    scans = tuple(tuple(name if i == index else part for i, part in enumerate(BASE_SCAN)) for name in names)
    return bids_tree(tmp_path / "s", {subject: scans for subject in SUBJECTS})


def _run_bids(main_module, monkeypatch, tmp_path, subjects, *answers: str):
    """main() in BIDS mode on a terminal with ``answers``; return the terminal, exit status and stage argv."""
    terminal = _terminal(monkeypatch, *answers)
    config = _config(main_module, tmp_path, subjects)
    config.dataset.bids = True
    config.dataset.path_to_graph = None  # graph discovery: the default names the classic t1mri graph folder
    status, argv = _run_stages(main_module, monkeypatch, config)
    return terminal, status, argv


def _kept(argv, tmp_path, subjects, entity: str) -> set[tuple[str, str]]:
    """(subject folder, ``entity`` folder name) of each graph stage 2 keeps."""
    return graph_folders(stage2_graphs_map(argv[STAGE2], tmp_path / "stage2"), subjects, ENTITIES[entity][2])


@ENTITY_PARAMS
def test_bids_prompt_lists_each_folder_name(main_module, monkeypatch, tmp_path, entity):
    """Two ses- (run-, ana-) folders per subject folder on a terminal: one answer read after a prompt naming both."""
    names = _names(entity, 1, 2)
    terminal, _status, _argv = _run_bids(main_module, monkeypatch, tmp_path, _tree(tmp_path, entity, names), "*")
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} answers read for two {entity} folders per subject"
    for name in names:
        assert name in terminal.written(), f"the {entity} prompt lacks {name!r}: {terminal.written()!r}"


@pytest.mark.parametrize("entity", ["run", "analysis"])
def test_bids_answer_all_feeds_stage2(main_module, monkeypatch, tmp_path, entity):
    """Answer * to the run (analysis) prompt: stage 2 keeps the graphs of each listed run- (ana-) folder."""
    names = _names(entity, 1, 2)
    subjects = _tree(tmp_path, entity, names)
    terminal, status, argv = _run_bids(main_module, monkeypatch, tmp_path, subjects, ANSWER_EVERY)
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} answers read for two {entity} folders per subject"
    assert STAGE2 in argv, f"stage 2 did not run after the answer * (exit status {status})"
    kept = _kept(argv, tmp_path, subjects, entity)
    assert kept == {(subject, name) for subject in SUBJECTS for name in names}, f"stage 2 keeps {sorted(kept)}"


@ENTITY_PARAMS
@pytest.mark.parametrize("answer", [(1,), (1, 10)], ids=["one_named", "two_named"])
def test_bids_answered_names_feed_stage2(main_module, monkeypatch, tmp_path, entity, answer):
    """X-1, X-2 and X-10 listed: answering X-1 (X-1,X-10) keeps those folders alone in stage 2, not X-10 for X-1."""
    subjects = _tree(tmp_path, entity, _names(entity, 1, 2, 10))
    reply = ",".join(_names(entity, *answer))
    terminal, status, argv = _run_bids(main_module, monkeypatch, tmp_path, subjects, reply)
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} answers read for three {entity} folders per subject"
    assert STAGE2 in argv, f"stage 2 did not run after the answer {reply!r} (exit status {status})"
    kept = _kept(argv, tmp_path, subjects, entity)
    expected = {(subject, name) for subject in SUBJECTS for name in _names(entity, *answer)}
    assert kept == expected, f"stage 2 keeps {sorted(kept)} after the answer {reply!r}"
