"""main.py --auto on classic subject folders holding several acquisition folders: the first one, written and logged.

Task TASK-AUTO-BDRABCZUK-C40410303DF5 (epic TASK-AUTO-BDRABCZUK-8A14E5C48CF2); user decision 2026-12-07: --auto takes
the first candidate in sorted read order (natural order: 3TV2 before 3TV10). User rule 2026-11-30: every automatic pick
is logged with its candidates.

- REQ recorded by red for this Task (alm links on the Task root): an open acquisition choice of a classic subject
  folder takes its first acquisition folder, written as that subject folder's line of the dataset.scan_choices
  answers file.
- REQ-AUTO-BDRABCZUK-DF979FE5ADF5 (reused): one INFO record per pick, naming the choice in the words of its prompt
  question ("Acquisition folders of <subject folder>"), the candidates and the pick.

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only; subject ids
are made up.
"""

import logging

import pytest

from champollion_pipeline.utils.scan_choices import read_scan_choices
from tests.acquisition_choice_fixtures import MAIN_GRAPH_FOLDER, SCAN_CHOICES_OPTION, classic_tree, scan_choices_file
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
# aa01: natural order 3TV2 before 3TV10 (a plain string sort puts 3TV10 first); bb02: 3TV0 before 3TV1.
OPEN_ACQUISITIONS = {"aa01": ("3TV10", "3TV2"), "bb02": ("3TV1", "3TV0")}
FIRST_ACQUISITION = {"aa01": "3TV2", "bb02": "3TV0"}
NATURAL_CANDIDATES = {"aa01": ("3TV2", "3TV10"), "bb02": ("3TV0", "3TV1")}
LINED = {"bb02": "3TV1"}  # a --scan-choices line deciding bb02: kept, aa01 still picked
# The words of the acquisition prompt question (scan_choice._ask_acquisition), compared lowercase.
CHOICE_WORDS = "acquisition folders of {subject}"


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _answers(effective) -> dict[str, tuple[str, ...]]:
    """Subject folder -> acquisition folders of the answers file dataset.scan_choices names; fails without one."""
    path = effective.dataset.scan_choices
    assert path, "dataset.scan_choices names no answers file"
    return {subject: choice.acquisitions for subject, choice in read_scan_choices(path).items()}


@pytest.mark.parametrize("stream", ["batch", "terminal"])
@pytest.mark.parametrize("lined", [False, True], ids=["no_line", "line_for_bb02"])
def test_auto_writes_first_acquisition_folder_of_each_open_subject_folder(
    main_module, monkeypatch, tmp_path, stream, lined
):
    """--auto, empty --session, no --acquisition-default: each open classic subject folder gets its first acquisition
    folder in natural order as its line of the answers file, with no answer read on a terminal; a subject folder
    decided by a --scan-choices line keeps that line (REQ of this Task; REQ-AUTO-BDRABCZUK-67F2A6E36393)."""
    terminal = _batch(monkeypatch) if stream == "batch" else _terminal(monkeypatch)
    subjects = classic_tree(tmp_path / "s", OPEN_ACQUISITIONS, MAIN_GRAPH_FOLDER)
    args = (SCAN_CHOICES_OPTION, str(scan_choices_file(tmp_path / "choices.tsv", LINED))) if lined else ()
    effective = _effective_config(
        main_module, monkeypatch, _config(main_module, tmp_path, subjects), *args, AUTO_OPTION
    )
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} reads from standard input with --auto"
    expected = {**FIRST_ACQUISITION, **LINED} if lined else FIRST_ACQUISITION
    answers = _answers(effective)
    assert answers == {subject: (name,) for subject, name in expected.items()}, f"answers file lines {answers}"


def _pick_records(pipeline_caplog, subject: str) -> list[str]:
    """INFO records naming the acquisition choice of ``subject`` (lowercase) and each of its acquisition folders."""
    words = CHOICE_WORDS.format(subject=subject)
    messages = [record.getMessage() for record in pipeline_caplog.records if record.levelno == logging.INFO]
    return [
        message
        for message in messages
        if words in message.lower() and all(name in message for name in NATURAL_CANDIDATES[subject])
    ]


def test_auto_acquisition_pick_logs_one_info_record(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """No terminal, --auto: each acquisition pick is one INFO record naming the choice in the words of its prompt
    question, the candidates and the pick, the pick named apart from the candidates
    (REQ-AUTO-BDRABCZUK-DF979FE5ADF5)."""
    _batch(monkeypatch)
    subjects = classic_tree(tmp_path / "s", OPEN_ACQUISITIONS, MAIN_GRAPH_FOLDER)
    _effective_config(main_module, monkeypatch, _config(main_module, tmp_path, subjects), AUTO_OPTION)
    for subject, pick in FIRST_ACQUISITION.items():
        records = _pick_records(pipeline_caplog, subject)
        assert len(records) == 1, f"{len(records)} INFO records name the acquisition choice of {subject}: {records}"
        assert records[0].count(pick) >= 2, f"the pick {pick} is not named beside the candidates: {records[0]!r}"
