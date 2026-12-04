"""main.py without a terminal on subject folders holding more than one t1mri acquisition folder (headless choice).

TASK-ARGDISC-BDRABCZUK-1975F8F58041 (user decision 2026-11-30 12:15; user rule 13:35 "If there are choices make them
interractive", REQ-ARGDISC-BDRABCZUK-71E60394075A). Without --session the run stops with exit status 2 and names the
acquisition folders found; --session also matches a classic acquisition folder name (for example --session 3TV0).

- REQ-ARGDISC-BDRABCZUK-F0BFE2C3686D (supersedes BB6BED33018F, user decision 2026-12-03 09:20): no terminal,
  dataset.session empty, a subject folder left with more than one acquisition folder and no --scan-choices line:
  exit status 2 (sequential mode with run_cortical_tiles enabled only). A non-empty --session keeps every acquisition
  folder it matches (REQ-ARGDISC-BDRABCZUK-8208E6802FF5).
- REQ-ARGDISC-BDRABCZUK-054F91BBF544: that stop logs an ERROR naming each acquisition folder name and --session.
- REQ-ARGDISC-BDRABCZUK-74ED394C3819: the --session help text names the classic t1mri acquisition folder.
- REQ-ARGDISC-BDRABCZUK-2F69EF058724 (user decision 2026-11-30 14:22 "Exact name wins"): the --session, --run and
  --analysis help text states that a value equal to a folder name selects only that folder.

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only.
"""

import re

import pytest

from tests.acquisition_choice_fixtures import SESSION_OPTION, assert_session_runs_stage2, classic_tree
from tests.main_input_autodetect_harness import (
    BATCH_CASES,
    STAGE2,
    _assert_error_contains,
    _assert_stopped,
    _batch,
    _config,
    _exit_status,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _streams,
)

pytestmark = pytest.mark.unit  # noqa: V107

TWO_ACQUISITIONS = {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV1")}
ONE_ACQUISITION_EACH = {"aa01": ("3TV0",), "aa02": ("3TV1",)}


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    return _main_module_under_test(monkeypatch, tmp_path)


@BATCH_CASES
def test_several_acquisitions_in_batch_exit_2(main_module, monkeypatch, tmp_path, ttys):
    """Two acquisition folders per subject, no --session, no terminal: exit status 2 before any stage."""
    _streams(monkeypatch, *ttys)
    config = _stop_config(main_module, tmp_path, classic_tree(tmp_path / "subjects", TWO_ACQUISITIONS))
    _assert_stopped(*_run_stages(main_module, monkeypatch, config), expected=2)


def test_session_in_batch_runs_stage2(main_module, monkeypatch, tmp_path):
    """--session 3TV1 makes the choice: the run goes on to stage 2."""
    assert_session_runs_stage2(main_module, monkeypatch, tmp_path, TWO_ACQUISITIONS, "3TV1")


def test_one_acquisition_per_subject_in_batch_runs_stage2(main_module, monkeypatch, tmp_path):
    """One acquisition folder per subject folder leaves nothing to choose: the run goes on to stage 2."""
    _batch(monkeypatch)
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "subjects", ONE_ACQUISITION_EACH))
    status, argv = _run_stages(main_module, monkeypatch, config)
    assert STAGE2 in argv, f"stage 2 did not run with one acquisition per subject (exit status {status})"


def test_batch_error_names_acquisitions_and_session_option(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """The stop's ERROR record names 3TV0, 3TV1 and the --session option."""
    _batch(monkeypatch)
    config = _config(main_module, tmp_path, classic_tree(tmp_path / "subjects", TWO_ACQUISITIONS))
    _run_stages(main_module, monkeypatch, config)
    _assert_error_contains(pipeline_caplog, "3TV0", "3TV1", SESSION_OPTION)


def _help_entry(main_module, monkeypatch, tmp_path, option: str) -> str:
    """The options entry of ``option`` in the --help text, whitespace folded."""
    terminal = _batch(monkeypatch)
    config = _config(main_module, tmp_path, "")
    status = _exit_status(main_module, monkeypatch, config, "--help")
    assert status == 0, f"--help exit status {status}"
    text = " ".join(terminal.written().split())
    entry = re.search(rf"(?<!\[){option} REGEX .*?(?= --[a-z]|$)", text)  # the options entry, not the usage
    assert entry is not None, f"no {option} entry in the help text: {text!r}"
    return entry[0]


@pytest.mark.parametrize("option", [SESSION_OPTION, "--run", "--analysis"])
def test_filter_help_states_exact_name_rule(main_module, monkeypatch, tmp_path, option):
    """The --session (--run, --analysis) entry says that a value equal to a folder name selects that folder alone."""
    entry = _help_entry(main_module, monkeypatch, tmp_path, option)
    assert re.search(r"\b(equal|equals|exact|exactly)\b", entry), (
        f"the {option} help states no exact name rule: {entry!r}"
    )


def test_session_help_names_classic_acquisition_folder(main_module, monkeypatch, tmp_path):
    """The --session entry of the --help text names the classic t1mri acquisition folder."""
    terminal = _batch(monkeypatch)
    config = _config(main_module, tmp_path, "")
    status = _exit_status(main_module, monkeypatch, config, "--help")
    assert status == 0, f"--help exit status {status}"
    text = " ".join(terminal.written().split())
    entry = re.search(rf"(?<!\[){SESSION_OPTION} REGEX .*?(?= --[a-z]|$)", text)  # the options entry, not the usage
    assert entry is not None, f"no {SESSION_OPTION} entry in the help text: {text!r}"
    assert "t1mri" in entry[0], f"the {SESSION_OPTION} help names no t1mri folder: {entry[0]!r}"
    assert "acquisition" in entry[0], f"the {SESSION_OPTION} help names no acquisition folder: {entry[0]!r}"
