"""champollion-pipeline --plan and the run's interactive choices: no prompt, the acquisition candidates reported.

TASK-GUI-BDRABCZUK-126B74E46CA4. User rule 2026-11-30 (interactive choices: ask on a terminal, else a filter flag or
exit status 2). Choices made at red for the plan, which a GUI runs with no terminal to answer on:

- acquisition choices (classic subject folders, run_cortical_tiles enabled, outside BIDS mode): listed under
  acquisition_choices, in natural order, instead of a prompt or a stop; a --scan-choices line removes its subject;
- the input kind and subjects folder choices decide every later field: the plan stops as the same command without
  --plan stops without a terminal;
- nothing is read from standard input, on a terminal too (BIDS filters keep every scan, as without a terminal);
- streaming mode: refused, exit status 2 with one ERROR record, before any stage.

Harness: tests/main_input_autodetect_harness.py (fake terminal, mocked stage scripts). Trees: names only.
"""

import json
import sys
from pathlib import Path

import pytest

from tests.acquisition_choice_fixtures import (
    SCAN_CHOICES_OPTION,
    SESSION_OPTION,
    bids_tree,
    classic_tree,
    scan_choices_file,
)
from tests.main_input_autodetect_harness import (
    DATASETS,
    MORPHOLOGIST_6,
    STAGE2,
    _batch,
    _config,
    _error_messages,
    _exit_status,
    _main_module_under_test,
    _run_stages,
    _terminal,
)
from tests.stage2_layout import _stub_whole_brain_functions  # noqa: F401, V103 - autouse fixture

pytestmark = pytest.mark.unit  # noqa: V107

PLAN_OPTION = "--plan"
ACQUISITION_DEFAULT_OPTION = "--acquisition-default"
STREAMING_MODE = "streaming"
ANSWERS = ("3TV0", "3TV0", "*", "*", "*", "t1", "1")
STOP_CASES = ("both", "sourcedata", "two_outputs")


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    module = _main_module_under_test(monkeypatch, tmp_path)

    def _refuse(*_args, **_kwargs):
        raise AssertionError("a pipeline run started under --plan")

    monkeypatch.setattr(module.PipelineOrchestrator, "run", _refuse)
    return module


def _morphologist_root(tmp_path: Path, acquisitions: dict[str, tuple[str, ...]]) -> Path:
    """Dataset root whose derivatives/morphologist-6.0 subjects folder holds the classic scans ``acquisitions``."""
    root = tmp_path / "morpho"
    classic_tree(root.joinpath(*MORPHOLOGIST_6), acquisitions)
    return root


def _plan(main_module, monkeypatch, config, *args: str) -> dict:
    """The --plan JSON object of main() on ``config``; fails unless the exit status is 0. Streams set by the caller."""
    status = _exit_status(main_module, monkeypatch, config, PLAN_OPTION, *args)
    stdout = sys.stdout.getvalue()
    assert status == 0, f"--plan exit status {status}, expected 0; standard output: {stdout!r}"
    return json.loads(stdout)


def test_plan_lists_acquisition_choices(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-530B199285BF: aa01 keeps two acquisition folders: listed in natural order; aa02, one folder, is
    left out."""
    _batch(monkeypatch)
    root = _morphologist_root(tmp_path, {"aa01": ("3TV10", "3TV2"), "aa02": ("3TV0",)})
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, root), "--stages", STAGE2)
    assert plan.get("acquisition_choices") == {"aa01": ["3TV2", "3TV10"]}, plan


def test_plan_acquisition_choices_leave_out_scan_choices_lines(main_module, monkeypatch, tmp_path):
    """REQ-GUI-BDRABCZUK-530B199285BF: a --scan-choices line names aa01's acquisition: only aa02 is listed."""
    _batch(monkeypatch)
    root = _morphologist_root(tmp_path, {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV1")})
    choices = scan_choices_file(tmp_path / "choices.tsv", {"aa01": "3TV1"})
    config = _config(main_module, tmp_path, root)
    plan = _plan(main_module, monkeypatch, config, "--stages", STAGE2, SCAN_CHOICES_OPTION, str(choices))
    assert plan.get("acquisition_choices") == {"aa02": ["3TV0", "3TV1"]}, plan


def _input_qc_ids(plan: dict) -> list[str]:
    """The participant_id of each input_qc row of ``plan``, sorted."""
    rows = plan.get("input_qc")
    assert isinstance(rows, list), plan
    return sorted(str(row["participant_id"]) for row in rows)


def test_plan_acquisition_choices_empty_with_session(main_module, monkeypatch, tmp_path):
    """REQ-SCANKEY-BDRABCZUK-59EF18366597 (DEF-SCANKEY-BDRABCZUK-87980D2DFD50): --session 3TV keeps both acquisition
    folders of aa01; the run asks nothing (choose_scans: a non-empty --session means no prompt and no stop), so
    acquisition_choices is the empty object."""
    _batch(monkeypatch)
    root = _morphologist_root(tmp_path, {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0",)})
    config = _config(main_module, tmp_path, root)
    plan = _plan(main_module, monkeypatch, config, "--stages", STAGE2, SESSION_OPTION, "3TV")
    assert plan.get("acquisition_choices") == {}, plan


def test_plan_applies_acquisition_default_to_input_qc_rows(main_module, monkeypatch, tmp_path):
    """REQ-SCANKEY-BDRABCZUK-DA7B7092A372 (DEF-SCANKEY-BDRABCZUK-F4232850EEA3): --acquisition-default 3TV0 then 3TV2
    decides aa01 (3TV0) and aa02 (3TV2): input_qc holds one row each, keyed <subject>_<acquisition> (user decision
    2026-12-04 Q1: a named acquisition keys the scan), none for the acquisition folders the defaults leave out."""
    _batch(monkeypatch)
    root = _morphologist_root(tmp_path, {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV1", "3TV2")})
    defaults = [arg for name in ("3TV0", "3TV2") for arg in (ACQUISITION_DEFAULT_OPTION, name)]
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, root), "--stages", STAGE2, *defaults)
    assert _input_qc_ids(plan) == ["aa01_3TV0", "aa02_3TV2"], plan


def test_plan_applies_scan_choices_to_input_qc_rows(main_module, monkeypatch, tmp_path):
    """REQ-SCANKEY-BDRABCZUK-DA7B7092A372: a --scan-choices line gives aa01 3TV1 (the line wins over the default);
    --acquisition-default 3TV0 decides aa02: input_qc holds aa01_3TV1 and aa02_3TV0 only, as the real run keys them."""
    _batch(monkeypatch)
    root = _morphologist_root(tmp_path, {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV1")})
    choices = scan_choices_file(tmp_path / "choices.tsv", {"aa01": "3TV1"})
    args = ("--stages", STAGE2, SCAN_CHOICES_OPTION, str(choices), ACQUISITION_DEFAULT_OPTION, "3TV0")
    plan = _plan(main_module, monkeypatch, _config(main_module, tmp_path, root), *args)
    assert _input_qc_ids(plan) == ["aa01_3TV1", "aa02_3TV0"], plan


def _acquisitions_config(main_module, tmp_path):
    root = _morphologist_root(tmp_path, {"aa01": ("3TV0", "3TV1"), "aa02": ("3TV0", "3TV1")})
    return _config(main_module, tmp_path, root)


def _bids_config(main_module, tmp_path):
    scans = (("ses-1", "run-0", "ana-0"), ("ses-2", "run-0", "ana-0"))
    subjects = bids_tree(tmp_path / "s", {"sub-01": scans, "sub-02": scans})
    config = _config(main_module, tmp_path, subjects)
    config.dataset.bids = True  # noqa: V101
    config.dataset.path_to_graph = None  # noqa: V101 - graph discovery
    return config


@pytest.mark.parametrize("make_config", [_acquisitions_config, _bids_config], ids=["acquisitions", "bids"])
def test_plan_reads_nothing_from_standard_input(main_module, monkeypatch, tmp_path, make_config):
    """REQ-GUI-BDRABCZUK-02E72A3236FD: on a terminal with answers waiting, the plan of a run with open choices reads no
    answer."""
    terminal = _terminal(monkeypatch, *ANSWERS)
    _plan(main_module, monkeypatch, make_config(main_module, tmp_path), "--stages", STAGE2)
    assert terminal.stdin.reads == 0, f"--plan read {terminal.stdin.reads} answers from standard input"


@pytest.mark.parametrize("case", STOP_CASES)
def test_plan_stops_on_an_input_choice_as_without_terminal(main_module, monkeypatch, tmp_path, case):
    """REQ-GUI-BDRABCZUK-F387E3A904A5: an input kind or subjects folder choice: the plan, on a terminal, stops with the
    exit status of the
    command without --plan run without a terminal, and reads no answer."""
    dataset = DATASETS[case](tmp_path)
    _batch(monkeypatch)
    expected, argv = _run_stages(main_module, monkeypatch, _config(main_module, tmp_path, dataset))
    assert expected not in (0, None), f"the command without --plan did not stop (exit status {expected})"
    assert not argv, f"stages ran before the stop: {sorted(argv)}"
    terminal = _terminal(monkeypatch, *ANSWERS)
    status = _exit_status(main_module, monkeypatch, _config(main_module, tmp_path, dataset), PLAN_OPTION)
    assert terminal.stdin.reads == 0, f"--plan read {terminal.stdin.reads} answers from standard input"
    assert status == expected, f"--plan exit status {status}, expected {expected}"


def test_plan_in_streaming_mode_exits_2(main_module, monkeypatch, tmp_path, pipeline_caplog):
    """REQ-GUI-BDRABCZUK-DF840A45181F, REQ-GUI-BDRABCZUK-09B38A92BAF0: streaming mode: one ERROR record naming --plan
    and streaming mode, exit status 2, no stage."""
    streaming = []
    monkeypatch.setattr(main_module, "_run_streaming_mode", lambda *a, **k: streaming.append(a) or 0)
    _batch(monkeypatch)
    config = _config(main_module, tmp_path, DATASETS["morphologist"](tmp_path))
    config.mode = STREAMING_MODE  # noqa: V101
    config.dataset.embeddings_only = True  # noqa: V101
    status = _exit_status(main_module, monkeypatch, config, PLAN_OPTION)
    errors = [message for message in _error_messages(pipeline_caplog) if PLAN_OPTION in message]
    assert len(errors) == 1 and STREAMING_MODE in errors[0], _error_messages(pipeline_caplog)
    assert streaming == [], "the streaming run started under --plan"
    assert status == 2, f"--plan in streaming mode: exit status {status}"
