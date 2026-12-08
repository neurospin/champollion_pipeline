"""main.py --auto in BIDS mode on graph-only subject folders holding several ses-, run- or ana- folders.

Task TASK-AUTO-BDRABCZUK-C40410303DF5 (epic TASK-AUTO-BDRABCZUK-8A14E5C48CF2); user decision 2026-12-07: --auto takes
the first candidate in sorted read order (natural order: X-2 before X-10). User rule 2026-11-30: every automatic pick
is logged with its candidates.

- REQ recorded by red for this Task (alm links on the Task root): an empty --session, --run or --analysis takes the
  first folder name in natural order, regex-escaped and followed by $ (the form a prompt answer gives; the replay
  config holds it, the answers file has no column for it).
- REQ-AUTO-BDRABCZUK-DF979FE5ADF5 (reused): one INFO record per pick, naming the choice in the words of its prompt
  question ("<prefix> folders to keep"), the candidates and the pick.

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only.
"""

import logging
import re

import pytest

from tests.acquisition_choice_fixtures import bids_tree
from tests.main_input_autodetect_harness import (
    _batch,
    _config,
    _effective_config,
    _main_module_under_test,
    _terminal,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

AUTO_OPTION = "--auto"
SUBJECTS = ("sub-01", "sub-02")
BASE_SCAN = ("ses-1", "run-0", "ana-0")
# entity (DatasetConfig field) -> (folder prefix, index in a (ses, run, ana) scan)
ENTITIES = {"session": ("ses-", 0), "run": ("run-", 1), "analysis": ("ana-", 2)}
# Natural order puts X-2 before X-10; a plain string sort puts X-10 first.
NUMBERS = (10, 2)
FIRST_NUMBER = 2
# The words of the BIDS prompt question (scan_choice._choose_bids_filters), compared lowercase.
CHOICE_WORDS = "{prefix} folders"


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _name(entity: str, number: int) -> str:
    return f"{ENTITIES[entity][0]}{number}"


def _tree(tmp_path, entity: str):
    """Each graph-only subject folder holds one scan per number of NUMBERS for ``entity``, the others as BASE_SCAN."""
    index = ENTITIES[entity][1]
    scans = tuple(
        tuple(_name(entity, number) if i == index else part for i, part in enumerate(BASE_SCAN)) for number in NUMBERS
    )
    return bids_tree(tmp_path / "s", {subject: scans for subject in SUBJECTS})


def _auto_bids_config(main_module, monkeypatch, tmp_path, entity: str):
    """main() with --auto in BIDS mode on the tree of ``entity``; return the configuration the pipeline ran with."""
    config = _config(main_module, tmp_path, _tree(tmp_path, entity))
    config.dataset.bids = True
    config.dataset.path_to_graph = None  # graph discovery: the default names the classic t1mri graph folder
    return _effective_config(main_module, monkeypatch, config, AUTO_OPTION)


@pytest.mark.parametrize("stream", ["batch", "terminal"])
@pytest.mark.parametrize("entity", list(ENTITIES))
def test_auto_sets_empty_bids_filter_to_first_folder(main_module, monkeypatch, tmp_path, entity, stream):
    """--auto, BIDS mode, two ses- (run-, ana-) folders per subject folder and that option empty: the option becomes
    the first folder name in natural order, regex-escaped and followed by $, with no answer read on a terminal."""
    terminal = _batch(monkeypatch) if stream == "batch" else _terminal(monkeypatch)
    effective = _auto_bids_config(main_module, monkeypatch, tmp_path, entity)
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} reads from standard input with --auto"
    expected = re.escape(_name(entity, FIRST_NUMBER)) + "$"
    value = getattr(effective.dataset, entity)
    assert value == expected, f"--{entity} {value!r}, expected {expected!r}"


@pytest.mark.parametrize("entity", list(ENTITIES))
def test_auto_bids_pick_logs_one_info_record(main_module, monkeypatch, tmp_path, pipeline_caplog, entity):
    """No terminal, --auto, BIDS mode: the pick is one INFO record naming the choice in the words of its prompt
    question, the candidates and the pick, the pick named apart from the candidates
    (REQ-AUTO-BDRABCZUK-DF979FE5ADF5)."""
    _batch(monkeypatch)
    _auto_bids_config(main_module, monkeypatch, tmp_path, entity)
    words = CHOICE_WORDS.format(prefix=ENTITIES[entity][0])
    candidates = tuple(_name(entity, number) for number in NUMBERS)
    messages = [record.getMessage() for record in pipeline_caplog.records if record.levelno == logging.INFO]
    records = [m for m in messages if words in m.lower() and all(name in m for name in candidates)]
    assert len(records) == 1, f"{len(records)} INFO records name the {entity} choice and {candidates}: {records}"
    pick = _name(entity, FIRST_NUMBER)
    assert records[0].count(pick) >= 2, f"the pick {pick} is not named beside the candidates: {records[0]!r}"
