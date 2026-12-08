"""main.py --auto: the option, the first candidate taken without a prompt, the decided choices kept, the pick log, and
the runs without --auto (a terminal asks, no terminal stops as before).

Task TASK-AUTO-BDRABCZUK-C7506867BC58 (epic TASK-AUTO-BDRABCZUK-8A14E5C48CF2); user decision 2026-12-07: --auto takes
the first candidate in sorted read order. Requirements: one per test below (alm links on the Task root).
Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only; subject ids
are made up.
"""

import dataclasses
import logging
import os
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from champollion_pipeline.utils.input_kind import InputKind, detect_input_kind
from tests.acquisition_choice_fixtures import (
    MAIN_GRAPH_FOLDER,
    SCAN_CHOICES_OPTION,
    classic_tree,
    graph_folders,
    scan_choices_file,
    stage2_graphs_map,
)
from tests.main_input_autodetect_harness import (
    INPUT_KIND_OPTION,
    KINDS,
    STAGE2,
    _assert_error_contains,
    _assert_stopped,
    _batch,
    _both_dataset,
    _candidates,
    _config,
    _effective_config,
    _main_module_under_test,
    _run_stages,
    _sourcedata_dataset,
    _stop_config,
    _terminal,
    _two_outputs_dataset,
    _write_t1,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

AUTO_OPTION = "--auto"
GRAPHS_OPTION = "--morphologist-graphs"
ACQUISITION_DEPTH = 2  # <subject>/t1mri/<acquisition>
# The words of each choice prompt question (input_kind_choice._KIND_QUESTION and _FOLDER_QUESTION), compared lowercase.
KIND_CHOICE_NAME = "input kind"
FOLDER_CHOICE_NAME = "subjects folder"


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


def _mixed_two_outputs_dataset(tmp_path: Path) -> Path:
    """Dataset root holding a top-level T1 file and two Morphologist outputs: both kinds, two subjects folders."""
    root = _two_outputs_dataset(tmp_path)
    _write_t1(root / "sub-01.nii.gz")
    assert detect_input_kind(str(root)) is InputKind.BOTH
    return root


# ====================== Stakeholder rule ======================


def test_auto_takes_first_candidate_at_each_choice(main_module, monkeypatch, tmp_path):
    """No terminal, --auto, both kinds and two subjects folders: the run goes on with the first candidate of each
    choice in sorted read order (morphologist before t1, the first subjects folder)
    (REQ-AUTO-BDRABCZUK-5B7BB04094F5)."""
    _batch(monkeypatch)
    root = _mixed_two_outputs_dataset(tmp_path)
    first_folder = _candidates(root)[0]
    effective = _effective_config(main_module, monkeypatch, _config(main_module, tmp_path, root), AUTO_OPTION)
    assert effective.dataset.input_kind == sorted(KINDS)[0], f"input kind {effective.dataset.input_kind!r}"
    assert effective.dataset.morphologist_graphs == os.path.abspath(first_folder), (
        f"subjects folder {effective.dataset.morphologist_graphs!r}, expected {first_folder!r}"
    )


# ====================== Without --auto ======================


@pytest.mark.parametrize("choice", ["input_kind", "subjects_folder"])
def test_without_auto_terminal_asks_each_open_choice(main_module, monkeypatch, tmp_path, choice):
    """Terminal, no --auto: the open choice is asked and its answer kept (REQ-AUTO-BDRABCZUK-797B6E1A43E0)."""
    if choice == "input_kind":
        root, answer = _both_dataset(tmp_path), "t1"
    else:
        root = _two_outputs_dataset(tmp_path)
        answer = _candidates(root)[1]
    terminal = _terminal(monkeypatch, answer)
    effective = _effective_config(main_module, monkeypatch, _config(main_module, tmp_path, root))
    assert terminal.stdin.reads, f"no answer was read on a terminal for the {choice} choice"
    if choice == "input_kind":
        assert effective.dataset.input_kind == answer, f"input kind {effective.dataset.input_kind!r}"
    else:
        assert effective.dataset.morphologist_graphs == os.path.abspath(answer)


@pytest.mark.parametrize("dataset", ["both", "sourcedata", "two_outputs"])
def test_without_auto_batch_stops_as_before(main_module, monkeypatch, tmp_path, pipeline_caplog, dataset):
    """No terminal, no --auto: each open choice ends with the exit status and ERROR record it gave before --auto
    (both kinds and sourcedata T1 files: 1, naming --input-kind; two subjects folders: 2, naming both)
    (REQ-AUTO-BDRABCZUK-184B7A2D998E)."""
    _batch(monkeypatch)
    if dataset == "two_outputs":
        root = _two_outputs_dataset(tmp_path)
        expected, texts = 2, _candidates(root)
    else:
        root = _both_dataset(tmp_path) if dataset == "both" else _sourcedata_dataset(tmp_path)
        expected, texts = 1, (INPUT_KIND_OPTION,)
    _assert_stopped(*_run_stages(main_module, monkeypatch, _stop_config(main_module, tmp_path, root)), expected)
    _assert_error_contains(pipeline_caplog, *texts)


# ====================== With --auto ======================


def test_auto_on_terminal_reads_no_answer(main_module, monkeypatch, tmp_path):
    """Terminal with no answer to give, --auto, two subjects folders: the run goes on with the first subjects folder
    and reads nothing from standard input (REQ-AUTO-BDRABCZUK-E45E0AF824C7)."""
    terminal = _terminal(monkeypatch)
    root = _two_outputs_dataset(tmp_path)
    first_folder = _candidates(root)[0]
    effective = _effective_config(main_module, monkeypatch, _config(main_module, tmp_path, root), AUTO_OPTION)
    assert terminal.stdin.reads == 0, f"{terminal.stdin.reads} reads from standard input with --auto"
    assert effective.dataset.morphologist_graphs == os.path.abspath(first_folder)


def _kept_input_kind_option(main_module, monkeypatch, tmp_path) -> None:
    """--input-kind t1 on both kinds: t1 stays, not the first kind morphologist."""
    config = _config(main_module, tmp_path, _both_dataset(tmp_path))
    effective = _effective_config(main_module, monkeypatch, config, INPUT_KIND_OPTION, "t1", AUTO_OPTION)
    assert effective.dataset.input_kind == "t1", f"input kind {effective.dataset.input_kind!r}"


def _kept_graphs_option(main_module, monkeypatch, tmp_path) -> None:
    """--morphologist-graphs naming the second subjects folder: it stays, not the first one."""
    root = _two_outputs_dataset(tmp_path)
    second = _candidates(root)[1]
    config = _config(main_module, tmp_path, root)
    effective = _effective_config(main_module, monkeypatch, config, GRAPHS_OPTION, second, AUTO_OPTION)
    assert os.path.abspath(effective.dataset.morphologist_graphs) == os.path.abspath(second)


def _kept_config_file_value(main_module, monkeypatch, tmp_path) -> None:
    """dataset.input_kind t1 in the --config YAML on both kinds: t1 stays."""
    content = dataclasses.asdict(_config(main_module, tmp_path, _both_dataset(tmp_path)))
    content["dataset"]["input_kind"] = "t1"
    replay = tmp_path / "replay.yaml"
    replay.write_text(yaml.safe_dump(content))
    effective = _effective_config(main_module, monkeypatch, None, "--config", str(replay), AUTO_OPTION)
    assert effective.dataset.input_kind == "t1", f"input kind {effective.dataset.input_kind!r}"


def _kept_scan_choices_line(main_module, monkeypatch, tmp_path) -> None:
    """aa01 holds 3TV0 and 3TV1, its --scan-choices line names 3TV1: stage 2 keeps 3TV1, not the first 3TV0."""
    subjects = classic_tree(tmp_path / "s", {"aa01": ("3TV0", "3TV1")}, MAIN_GRAPH_FOLDER)
    choices = scan_choices_file(tmp_path / "choices.tsv", {"aa01": "3TV1"})
    config = _config(main_module, tmp_path, subjects)
    status, argv = _run_stages(main_module, monkeypatch, config, SCAN_CHOICES_OPTION, str(choices), AUTO_OPTION)
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status})"
    graphs = stage2_graphs_map(argv[STAGE2], tmp_path / "stage2")
    kept = graph_folders(graphs, subjects, ACQUISITION_DEPTH)
    assert kept == {("aa01", "3TV1")}, f"stage 2 keeps {sorted(kept)}"


DECIDED_CASES: dict[str, Callable] = {
    "input_kind_option": _kept_input_kind_option,
    "graphs_option": _kept_graphs_option,
    "config_file_value": _kept_config_file_value,
    "scan_choices_line": _kept_scan_choices_line,
}


@pytest.mark.parametrize("case", sorted(DECIDED_CASES))
def test_auto_keeps_decided_choice(main_module, monkeypatch, tmp_path, case):
    """No terminal, --auto: a choice a command-line option, a --scan-choices line or a Config file value decides
    stays decided (REQ-AUTO-BDRABCZUK-67F2A6E36393)."""
    _batch(monkeypatch)
    DECIDED_CASES[case](main_module, monkeypatch, tmp_path)


def _info_records_naming(pipeline_caplog, choice_name: str, candidates: tuple[str, ...]) -> list[str]:
    """INFO records whose message names the choice (lowercase) and every candidate."""
    messages = [record.getMessage() for record in pipeline_caplog.records if record.levelno == logging.INFO]
    return [
        message
        for message in messages
        if choice_name in message.lower() and all(candidate in message for candidate in candidates)
    ]


@pytest.mark.parametrize("choice", ["input_kind", "subjects_folder"])
def test_auto_pick_logs_one_info_record(main_module, monkeypatch, tmp_path, pipeline_caplog, choice):
    """No terminal, --auto: each pick is one INFO record naming the choice in the words of its prompt question, the
    candidates and the pick (REQ-AUTO-BDRABCZUK-DF979FE5ADF5)."""
    _batch(monkeypatch)
    if choice == "input_kind":
        root, name, candidates, pick = _both_dataset(tmp_path), KIND_CHOICE_NAME, KINDS, "morphologist"
    else:
        root = _two_outputs_dataset(tmp_path)
        name, candidates = FOLDER_CHOICE_NAME, _candidates(root)
        pick = candidates[0]
    _effective_config(main_module, monkeypatch, _config(main_module, tmp_path, root), AUTO_OPTION)
    records = _info_records_naming(pipeline_caplog, name, candidates)
    assert len(records) == 1, f"{len(records)} INFO records name the {name} choice and {candidates}: {records}"
    assert pick in records[0]
