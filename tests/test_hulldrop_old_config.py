"""An old --config file holding the removed dataset.path_sk_with_hull key (TASK-HULLDROP-BDRABCZUK-B017A142A143).

USER DECISION 2026-12-21 21:46 (overrides the mask-style stop of 21:22): the run warns and goes ahead either way.
Given --allow-removed-keys, the --config file (a 1.0.0 replay file among them) runs as is: one WARNING naming the key
and the file, the key ignored, the file unchanged. Not given, the key is removed from the file (a backup of the file
kept beside it, one WARNING naming the key, the file and the backup) and the run goes ahead, so later replays are
clean. A run at a terminal asks which of the two (answers keep and update) unless --auto or the flag is given;
--auto and runs without a terminal follow the flag (absent: update). USER DECISIONS 2026-12-22 11:55: --plan asks
nothing, changes no file and logs one WARNING; answer keep sets dataset.allow_removed_keys (stage 2 gets the flag) and
logs the flag's WARNING; the backup is <file name>.<YYYYmmdd-HHMMSS>.bak and overwrites no file; a key that cannot be
removed gives one WARNING, the run keeps it and goes on; the question comes first, an unlisted answer or end of input
gives one ERROR and exit status 1. Requirement ids are given in each test's docstring.
"""

import logging
import os
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from champollion_pipeline.config import ConfigLoader
from tests.hulldrop_backups import backup_stamp, changed_files, take_backup_names
from tests.main_input_autodetect_harness import (
    MORPHOLOGIST_6,
    STAGE2,
    _batch,
    _both_dataset,
    _effective_config,
    _exit_status,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _t1_dataset,
    _terminal,
)
from tests.main_run_recorders import in_mode, recorded_runs

pytestmark = pytest.mark.unit  # noqa: V107

FIELD = "path_sk_with_hull"
CONFIG_KEY = f"dataset.{FIELD}"
OLD_VALUE = "t1mri/default_acquisition/default_analysis/segmentation"
FLAG = "--allow-removed-keys"
AUTO_OPTION = "--auto"
PLAN_OPTION = "--plan"
KEEP = "keep"
UPDATE = "update"
UNLISTED = "maybe"
CONFIG_FOLDER = "configs"
CONFIG_NAME = "replay_1.0.0.yaml"


def _write_old_config(config, path: Path) -> bytes:
    """Save ``config`` to ``path`` with dataset.path_sk_with_hull added, as a 1.0.0 replay file; return its bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ConfigLoader.save_to_yaml(config, str(path))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["dataset"][FIELD] = OLD_VALUE
    path.write_text(yaml.safe_dump(data, default_flow_style=False, sort_keys=False), encoding="utf-8")
    return path.read_bytes()


class OldConfigRun:
    """main.py, its runs recorders, and a --config file holding dataset.path_sk_with_hull."""

    def __init__(
        self,
        monkeypatch,
        tmp_path: Path,
        dataset: Callable[[Path], Path] = _t1_dataset,
        folder: str = "",
    ) -> None:
        """``dataset`` makes the input of the run; ``folder``, below tmp_path, holds the --config file."""
        self.monkeypatch = monkeypatch
        self.module, self.started = recorded_runs(monkeypatch, tmp_path)
        self.config = in_mode(_stop_config(self.module, tmp_path, dataset(tmp_path)), "sequential")
        self.path = tmp_path / folder / CONFIG_NAME
        self.original = _write_old_config(self.config, self.path)
        self.terminal = None

    def run_batch(self, *args: str) -> int | str | None:
        """Exit status of a run without a terminal, given ``args`` after --config."""
        self.terminal = _batch(self.monkeypatch)
        return _exit_status(self.module, self.monkeypatch, self.config, "--config", str(self.path), *args)

    def run_terminal(self, *args: str, answer: str = UPDATE) -> int | str | None:
        """Exit status of a run at a terminal ready to give ``answer``, given ``args`` after --config."""
        return self.run_answering((answer,), *args)

    def run_answering(self, answers: tuple[str, ...], *args: str) -> int | str | None:
        """Exit status of a run at a terminal giving ``answers`` then end of input, given ``args`` after --config."""
        self.terminal = _terminal(self.monkeypatch, *answers)
        return _exit_status(self.module, self.monkeypatch, self.config, "--config", str(self.path), *args)

    def folder_state(self) -> dict[str, bytes]:
        """Each entry of the folder of the --config file: its name and its bytes (empty for a folder)."""
        return {path.name: path.read_bytes() if path.is_file() else b"" for path in sorted(self.path.parent.iterdir())}

    def dataset_keys(self) -> dict:
        """The dataset mapping the --config file holds now."""
        return yaml.safe_load(self.path.read_text(encoding="utf-8"))["dataset"]

    def expected_after_removal(self) -> dict:
        """The dataset mapping the --config file held before the run, without the removed key."""
        dataset = yaml.safe_load(self.original.decode("utf-8"))["dataset"]
        del dataset[FIELD]
        return dataset

    def backups(self) -> list[Path]:
        """Files beside the --config file, other than it, holding the bytes it held before the run."""
        return [
            path
            for path in sorted(self.path.parent.iterdir())
            if path.is_file() and path != self.path and path.read_bytes() == self.original
        ]


@pytest.fixture
def old_config(monkeypatch, tmp_path):
    return OldConfigRun(monkeypatch, tmp_path)


@pytest.fixture
def foldered_config(monkeypatch, tmp_path):
    """OldConfigRun whose --config file sits alone in its own folder."""
    return OldConfigRun(monkeypatch, tmp_path, folder=CONFIG_FOLDER)


@pytest.fixture
def read_only_config(foldered_config):
    """foldered_config whose folder grants no write permission: no backup can be written beside the file."""
    if os.geteuid() == 0:
        pytest.skip("root writes into a folder without write permission")
    folder = foldered_config.path.parent
    folder.chmod(0o555)
    yield foldered_config
    folder.chmod(0o755)


def _stage_run_config(monkeypatch, tmp_path: Path):
    """main.py with its stage scripts left to the test, and the sequential config of a T1 input run."""
    module = _main_module_under_test(monkeypatch, tmp_path)
    return module, in_mode(_stop_config(module, tmp_path, _t1_dataset(tmp_path)), "sequential")


def _messages(pipeline_caplog, level: int) -> list[str]:
    return [record.getMessage() for record in pipeline_caplog.records if record.levelno == level]


# ====================== --allow-removed-keys given: the file runs as is ======================


def test_flag_logs_one_warning_naming_key_and_file(old_config, pipeline_caplog):
    """REQ-HULLDROP-BDRABCZUK-7B072B877FE6 (root 577AA4015044): naming the key and the --config file."""
    old_config.run_batch(FLAG)
    warnings = [message for message in _messages(pipeline_caplog, logging.WARNING) if CONFIG_KEY in message]
    assert len(warnings) == 1, f"{len(warnings)} WARNING records naming {CONFIG_KEY}, expected 1: {warnings}"
    assert str(old_config.path) in warnings[0], f"the WARNING record does not name {old_config.path}: {warnings}"


def test_flag_runs_the_pipeline(old_config):
    """REQ-HULLDROP-BDRABCZUK-23C0DEE41374 (root 70C9514E63C8)."""
    status = old_config.run_batch(FLAG)
    assert old_config.started == ["sequential"], f"{FLAG}: runs started {old_config.started} (exit status {status})"
    assert status == 0, f"{FLAG}: exit status {status}, expected 0"


def test_flag_leaves_config_file_unchanged(old_config):
    """REQ-HULLDROP-BDRABCZUK-17FD92D83DE7 (root FAE070E3B522); stakeholder REQ-HULLDROP-BDRABCZUK-848C7C67612E."""
    status = old_config.run_batch(FLAG)
    assert status == 0, f"{FLAG}: exit status {status}, expected 0"
    assert old_config.path.read_bytes() == old_config.original, f"{FLAG} changed {old_config.path}"


# ====================== --allow-removed-keys not given: the key is removed, the run goes ahead ======================


def test_no_terminal_no_flag_runs_the_pipeline(old_config):
    """REQ-HULLDROP-BDRABCZUK-828A154F9537 (root 1B8128D534A3)."""
    status = old_config.run_batch()
    assert old_config.started == ["sequential"], f"runs started {old_config.started} (exit status {status})"
    assert status == 0, f"exit status {status}, expected 0"


def test_no_terminal_no_flag_removes_key(old_config):
    """REQ-HULLDROP-BDRABCZUK-3A01DFCF7DA1 (root E8044CF5B24F; without --plan); stakeholder 848C7C67612E."""
    status = old_config.run_batch()
    assert old_config.dataset_keys() == old_config.expected_after_removal(), (
        f"the dataset mapping of {old_config.path} after the run (exit status {status}) is not the one before it "
        f"without {CONFIG_KEY}: {old_config.dataset_keys()}"
    )


def test_removal_keeps_a_backup_beside_the_file(old_config):
    """REQ-HULLDROP-BDRABCZUK-B871B6200E52."""
    status = old_config.run_batch()
    assert FIELD not in old_config.dataset_keys(), f"{CONFIG_KEY} not removed (exit status {status})"
    backups = old_config.backups()
    assert len(backups) == 1, f"{len(backups)} files beside {old_config.path} hold its bytes before the run: {backups}"


def test_removal_logs_one_warning_naming_key_file_and_backup(old_config, pipeline_caplog):
    """REQ-HULLDROP-BDRABCZUK-8357CC280BDE (root 469A2CA6483E)."""
    old_config.run_batch()
    warnings = [message for message in _messages(pipeline_caplog, logging.WARNING) if CONFIG_KEY in message]
    assert len(warnings) == 1, f"{len(warnings)} WARNING records naming {CONFIG_KEY}, expected 1: {warnings}"
    backups = old_config.backups()
    assert backups, f"no backup of {old_config.path} beside it"
    for text in (str(old_config.path), str(backups[0])):
        assert text in warnings[0], f"{text!r} not in the WARNING record: {warnings[0]}"


def test_auto_no_flag_removes_key_without_reading_an_answer(old_config):
    """REQ-HULLDROP-BDRABCZUK-0C6CE550B77F (root F3B143E791B2): --auto follows the absent flag (update)."""
    status = old_config.run_terminal(AUTO_OPTION)
    assert old_config.terminal.stdin.reads == 0, f"{old_config.terminal.stdin.reads} terminal answers read"
    assert FIELD not in old_config.dataset_keys(), f"{AUTO_OPTION}: {CONFIG_KEY} not removed (exit status {status})"


# ====================== At a terminal: the question ======================


def test_terminal_no_flag_asks_keep_or_update(old_config):
    """REQ-HULLDROP-BDRABCZUK-E1BAD98DF267 (root 5054A1C2C259; without --plan)."""
    status = old_config.run_terminal()
    assert old_config.terminal.stdin.reads == 1, (
        f"{old_config.terminal.stdin.reads} terminal answers read, expected 1 (exit status {status})"
    )
    written = old_config.terminal.written()
    for answer in (KEEP, UPDATE):
        assert answer in written, f"the question does not offer {answer!r}: {written!r}"


def test_answer_keep_leaves_config_file_unchanged(old_config):
    """REQ-HULLDROP-BDRABCZUK-B06082D1A9E5."""
    status = old_config.run_terminal(answer=KEEP)
    assert old_config.terminal.stdin.reads == 1, f"no question asked (exit status {status})"
    assert old_config.path.read_bytes() == old_config.original, f"answer {KEEP!r} changed {old_config.path}"


def test_answer_update_removes_key(old_config):
    """REQ-HULLDROP-BDRABCZUK-80E535F62660."""
    status = old_config.run_terminal(answer=UPDATE)
    assert old_config.terminal.stdin.reads == 1, f"no question asked (exit status {status})"
    assert old_config.dataset_keys() == old_config.expected_after_removal(), (
        f"answer {UPDATE!r}: the dataset mapping of {old_config.path} is not the one before the run without "
        f"{CONFIG_KEY}: {old_config.dataset_keys()}"
    )


def test_terminal_flag_runs_without_reading_an_answer(old_config):
    """REQ-HULLDROP-BDRABCZUK-96EB69357A15: the flag answers the question."""
    status = old_config.run_terminal(FLAG)
    assert old_config.terminal.stdin.reads == 0, f"{old_config.terminal.stdin.reads} terminal answers read"
    assert old_config.started == ["sequential"], f"{FLAG}: runs started {old_config.started} (exit status {status})"


# ====================== --plan: nothing asked, no file changed, one WARNING (decision 1) ======================


@pytest.mark.parametrize("at_terminal", [False, True], ids=["no_terminal", "terminal_auto"])
def test_plan_leaves_the_config_folder_unchanged(foldered_config, at_terminal):
    """REQ-HULLDROP-BDRABCZUK-CCC1566A42A1; F1B24A978F30 and FFC753E0E7FF superseded to exclude --plan."""
    before = foldered_config.folder_state()
    if at_terminal:
        status = foldered_config.run_terminal(PLAN_OPTION, AUTO_OPTION)
    else:
        status = foldered_config.run_batch(PLAN_OPTION)
    assert status == 0, f"{PLAN_OPTION}: exit status {status}, expected 0"
    assert foldered_config.folder_state() == before, (
        f"{PLAN_OPTION} changed the folder of {foldered_config.path}: {sorted(foldered_config.folder_state())}"
    )


def test_plan_reads_no_answer(old_config):
    """REQ-HULLDROP-BDRABCZUK-76F6F1881B42."""
    status = old_config.run_terminal(PLAN_OPTION)
    assert old_config.terminal.stdin.reads == 0, (
        f"{PLAN_OPTION}: {old_config.terminal.stdin.reads} terminal answers read (exit status {status})"
    )


def test_plan_logs_one_warning_naming_key_and_file(old_config, pipeline_caplog):
    """REQ-HULLDROP-BDRABCZUK-A6C6EBBB56E5."""
    old_config.run_batch(PLAN_OPTION)
    warnings = [message for message in _messages(pipeline_caplog, logging.WARNING) if CONFIG_KEY in message]
    assert len(warnings) == 1, f"{PLAN_OPTION}: {len(warnings)} WARNING records naming {CONFIG_KEY}: {warnings}"
    assert str(old_config.path) in warnings[0], f"the WARNING record does not name {old_config.path}: {warnings}"


# ====================== Answer keep: the flag for the stages, one WARNING (decisions 2 and 5) ======================


def test_answer_keep_stage2_args_carry_the_flag(monkeypatch, tmp_path):
    """REQ-HULLDROP-BDRABCZUK-E6191B0E14C5: main.py run with stages 1 and 2, their scripts mocked."""
    module, config = _stage_run_config(monkeypatch, tmp_path)
    path = tmp_path / CONFIG_FOLDER / CONFIG_NAME
    _write_old_config(config, path)
    # The subjects folder stage 1 would write: stage 2 checks it exists before any stage runs.
    Path(config.dataset.datasets_root, *MORPHOLOGIST_6).mkdir(parents=True)
    terminal = _terminal(monkeypatch, KEEP)
    status, argv = _run_stages(module, monkeypatch, config, "--config", str(path))
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} terminal answers read, expected 1 (status {status})"
    assert STAGE2 in argv, f"stage 2 did not run (exit status {status}, stages run {sorted(argv)})"
    assert FLAG in argv[STAGE2], f"answer {KEEP!r}: stage 2 arguments hold no {FLAG}: {argv[STAGE2]}"


def test_answer_keep_sets_allow_removed_keys(monkeypatch, tmp_path):
    """REQ-HULLDROP-BDRABCZUK-3647B70F2E9D: the DatasetConfig the orchestrator gets (streaming reads it too)."""
    module, config = _stage_run_config(monkeypatch, tmp_path)
    path = tmp_path / CONFIG_FOLDER / CONFIG_NAME
    _write_old_config(config, path)
    terminal = _terminal(monkeypatch, KEEP)
    run_config = _effective_config(module, monkeypatch, config, "--config", str(path))
    assert terminal.stdin.reads == 1, f"{terminal.stdin.reads} terminal answers read, expected 1"
    value = getattr(run_config.dataset, "allow_removed_keys", None)
    assert value is True, f"answer {KEEP!r}: dataset.allow_removed_keys of the run is {value!r}, expected True"


def test_answer_keep_logs_one_warning_naming_key_and_file(old_config, pipeline_caplog):
    """REQ-HULLDROP-BDRABCZUK-92FB05E856C8: the WARNING of --allow-removed-keys."""
    status = old_config.run_terminal(answer=KEEP)
    assert old_config.terminal.stdin.reads == 1, f"no question asked (exit status {status})"
    warnings = [message for message in _messages(pipeline_caplog, logging.WARNING) if CONFIG_KEY in message]
    assert len(warnings) == 1, f"answer {KEEP!r}: {len(warnings)} WARNING records naming {CONFIG_KEY}: {warnings}"
    assert str(old_config.path) in warnings[0], f"the WARNING record does not name {old_config.path}: {warnings}"


# ====================== The backup file name (decision 3) ======================


def test_backup_name_is_file_name_time_stamp_bak(foldered_config):
    """REQ-HULLDROP-BDRABCZUK-EF632B370617: <file name>.<YYYYmmdd-HHMMSS>.bak, the local time of the removal."""
    start = datetime.now().replace(microsecond=0)
    status = foldered_config.run_batch()
    end = datetime.now()
    backups = foldered_config.backups()
    assert len(backups) == 1, f"{len(backups)} backups of {foldered_config.path} (exit status {status}): {backups}"
    stamp = backup_stamp(foldered_config.path, backups[0])
    assert stamp is not None, f"backup name {backups[0].name!r} is not {CONFIG_NAME}.<YYYYmmdd-HHMMSS>.bak"
    assert start <= stamp <= end, f"backup time stamp {stamp} outside the run ({start} to {end})"


def test_removal_overwrites_no_existing_file(foldered_config):
    """REQ-HULLDROP-BDRABCZUK-01B915BD62FB: the backup names of the seconds around the run are taken beforehand."""
    taken = take_backup_names(foldered_config.path)
    status = foldered_config.run_batch()
    assert FIELD not in foldered_config.dataset_keys(), f"{CONFIG_KEY} not removed (exit status {status})"
    changed = changed_files(taken)
    assert not changed, f"files beside {foldered_config.path} overwritten or removed by the run: {changed}"
    backups = foldered_config.backups()
    assert len(backups) == 1, f"{len(backups)} backups of {foldered_config.path} beside it: {backups}"


# ====================== The key cannot be removed (decision 4) ======================


def test_failed_removal_logs_one_warning_naming_key_and_file(read_only_config, pipeline_caplog):
    """REQ-HULLDROP-BDRABCZUK-21D8BB0AAA87: the folder of the --config file grants no write permission."""
    read_only_config.run_batch()
    warnings = [message for message in _messages(pipeline_caplog, logging.WARNING) if CONFIG_KEY in message]
    assert len(warnings) == 1, f"{len(warnings)} WARNING records naming {CONFIG_KEY}, expected 1: {warnings}"
    assert str(read_only_config.path) in warnings[0], f"the WARNING does not name {read_only_config.path}: {warnings}"


def test_failed_removal_runs_the_pipeline(read_only_config):
    """REQ-HULLDROP-BDRABCZUK-C6EF1EB8826B."""
    status = read_only_config.run_batch()
    assert read_only_config.started == ["sequential"], f"runs started {read_only_config.started} (status {status})"
    assert status == 0, f"exit status {status}, expected 0"


def test_failed_removal_leaves_config_file_unchanged(read_only_config):
    """REQ-HULLDROP-BDRABCZUK-E03A5A678D63: the file itself stays writable; only its folder is not."""
    status = read_only_config.run_batch()
    assert read_only_config.path.read_bytes() == read_only_config.original, (
        f"{read_only_config.path} changed though no backup could be written (exit status {status})"
    )


# ====================== The question: first, and its stops (decision 6) ======================


def test_question_is_asked_before_the_input_kind_prompt(monkeypatch, tmp_path):
    """REQ-HULLDROP-BDRABCZUK-C1DBD701D666: an input holding T1 files and Morphologist graphs also asks its kind.

    Answers keep then t1: asked in another order, keep goes to the input kind prompt and main.py stops.
    """
    run = OldConfigRun(monkeypatch, tmp_path, dataset=_both_dataset)
    status = run.run_answering((KEEP, "t1"))
    assert run.terminal.stdin.reads == 2, f"{run.terminal.stdin.reads} terminal answers read, expected 2 ({status})"
    assert status == 0, f"exit status {status}, expected 0: {run.terminal.written()!r}"
    assert run.path.read_bytes() == run.original, f"answer {KEEP!r} changed {run.path}"


def test_unlisted_answer_logs_one_error(old_config, pipeline_caplog):
    """REQ-HULLDROP-BDRABCZUK-43A7909784A0."""
    status = old_config.run_terminal(answer=f"  {UNLISTED}  ")
    assert old_config.terminal.stdin.reads == 1, f"no question asked (exit status {status})"
    errors = _messages(pipeline_caplog, logging.ERROR)
    assert len(errors) == 1, f"answer {UNLISTED!r}: {len(errors)} ERROR records, expected 1: {errors}"


def test_unlisted_answer_exits_1_before_any_stage(old_config):
    """REQ-HULLDROP-BDRABCZUK-DF32693B93E3."""
    status = old_config.run_terminal(answer=UNLISTED)
    assert old_config.terminal.stdin.reads == 1, f"no question asked (exit status {status})"
    assert status == 1, f"answer {UNLISTED!r}: exit status {status}, expected 1"
    assert old_config.started == [], f"answer {UNLISTED!r}: runs started {old_config.started}"


def test_end_of_input_logs_one_error(old_config, pipeline_caplog):
    """REQ-HULLDROP-BDRABCZUK-5660F95CDA7F."""
    status = old_config.run_answering(())
    assert old_config.terminal.stdin.reads == 1, f"no question asked (exit status {status})"
    errors = _messages(pipeline_caplog, logging.ERROR)
    assert len(errors) == 1, f"end of input: {len(errors)} ERROR records, expected 1: {errors}"


def test_end_of_input_exits_1_before_any_stage(old_config):
    """REQ-HULLDROP-BDRABCZUK-B46AE6025390."""
    status = old_config.run_answering(())
    assert old_config.terminal.stdin.reads == 1, f"no question asked (exit status {status})"
    assert status == 1, f"end of input: exit status {status}, expected 1"
    assert old_config.started == [], f"end of input: runs started {old_config.started}"
