"""Default place of champollion-pipeline's own run log for a bare --log (TASK-LOGDEFAULT-BDRABCZUK-74919FDD8DF4).

User decision D4 2026-12-17 ("Dataset output folder"): a bare --log writes the run log of the champollion-pipeline run
to <datasets_root>/derivatives/.log/champollion_pipeline_<YYYYmmdd-HHMMSS>.log, next to the stage logs, never in the
current working directory. <datasets_root> is the dataset.datasets_root of the PipelineConfig the run executes, as the
input and output defaults resolve it.

Requirements:
    REQ-REFACTOR-BDRABCZUK-46E516AB195C: test_configless_input_bare_log_writes_run_log_under_datasets_root_derivatives
    REQ-LOGDEFAULT-BDRABCZUK-A69D001DE54B: test_bare_log_writes_no_main_run_log_under_working_directory
    REQ-LOGDEFAULT-BDRABCZUK-67FE6737E9EE: test_help_log_entry_names_datasets_root_derivatives_log

User decisions 2026-12-17 17:30 and 17:35 (design questions Q1, Q3):
    Q1, a bare --log whose run has an empty dataset.datasets_root: one ERROR naming --log <PATH>, exit status 2 before
        any stage (test_bare_log_without_datasets_root_exits_2_before_any_stage,
        test_bare_log_without_datasets_root_logs_one_error_naming_log_path).
    No file in the working directory by default: a run without --log and with an empty log_dir creates no .log folder
        below a working directory outside the dataset root
        (test_run_without_log_creates_no_log_folder_under_working_directory).
    Q3, the output written before the dataset root is known (argument dump, config loading, input-kind prompts) is
        spooled to a temporary file and moved into the run log once its path is known
        (test_bare_log_run_log_holds_output_written_before_config_resolution,
        test_bare_log_run_leaves_no_run_log_text_in_temporary_directory).

User decisions 2026-12-17 18:01 (EDGE) and 18:20:
    REQ-LOGDEFAULT-BDRABCZUK-2ADF32AB7BC3: test_run_without_any_logs_folder_exits_2_before_any_stage
    REQ-LOGDEFAULT-BDRABCZUK-DE3A56BA6938: test_run_without_any_logs_folder_logs_one_error_naming_the_remedies
    REQ-LOGDEFAULT-BDRABCZUK-79BA7706EA38: test_run_without_any_logs_folder_creates_no_file_under_working_directory
    REQ-LOGDEFAULT-BDRABCZUK-C41D81BC101F: test_log_dir_option_without_other_logs_folder_starts_the_first_stage
    REQ-LOGDEFAULT-BDRABCZUK-57571F869E6C: test_bare_log_run_log_holds_early_output_while_first_stage_runs (the spool
        moves into the run log mid-run, champollion_utils RunLogCapture.move_to)
"""

import importlib.util
import logging
import os
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import ClassVar

import pytest

CLI_PY = Path(__file__).resolve().parent.parent / "src" / "champollion_pipeline" / "cli.py"

SCRIPT_NAME = "champollion_pipeline"
STAMP_FORMAT = "%Y%m%d-%H%M%S"
RUN_LOG_NAME = re.compile(rf"{SCRIPT_NAME}_(\d{{8}}-\d{{6}})\.log")
HELP_RUN_LOG = f"<datasets_root>/derivatives/.log/{SCRIPT_NAME}_<YYYYmmdd-HHMMSS>.log"


class _StubOrchestrator:
    """Stands in for PipelineOrchestrator: records the config it gets, runs no stage, returns 0."""

    STAGE_REGISTRY: ClassVar[dict] = {}
    configs: ClassVar[list] = []
    runs: ClassVar[int] = 0

    def __init__(self, config):
        type(self).configs.append(config)

    def run(self) -> int:
        type(self).runs += 1
        return 0


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("_champollion_cli_run_log_default_under_test", CLI_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_log_files(root: Path) -> list[Path]:
    """Files named champollion_pipeline_<YYYYmmdd-HHMMSS>.log anywhere below *root*."""
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and RUN_LOG_NAME.fullmatch(p.name))


class _Cli:
    """champollion-pipeline loaded with no process setup and no update check, run from tmp_path/cwd."""

    def __init__(self, module, monkeypatch, tmp_path: Path):
        self.module = module
        self.monkeypatch = monkeypatch
        self.tmp_path = tmp_path
        self.cwd = tmp_path / "cwd"
        self.cwd.mkdir()

    def stub_orchestrator(self) -> type:
        stub = type("StubOrchestrator", (_StubOrchestrator,), {})
        stub.STAGE_REGISTRY = self.module.PipelineOrchestrator.STAGE_REGISTRY
        stub.configs = []
        stub.runs = 0
        self.monkeypatch.setattr(self.module, "PipelineOrchestrator", stub)
        return stub

    def run(self, *args: str) -> int:
        self.monkeypatch.setattr(sys, "argv", ["champollion-pipeline", *args])
        return self.module.main()

    def status(self, *args: str) -> int | str | None:
        """The exit status of a run, whether main() returns it or raises SystemExit."""
        try:
            return self.run(*args)
        except SystemExit as stop:
            return stop.code

    def config_without_datasets_root(self) -> Path:
        """A --config YAML whose dataset.datasets_root is empty, its outputs_path outside the working directory."""
        config = self.module.create_default_config()
        config.dataset.datasets_root = ""
        config.outputs_path = str(self.tmp_path / "outputs")
        path = self.tmp_path / "cfg" / "no_datasets_root.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.module.ConfigLoader.save_to_yaml(config, str(path))
        return path

    def config_without_logs_folder(self) -> Path:
        """A --config YAML with an empty log, log_dir, dataset.datasets_root and outputs_path."""
        config = self.module.create_default_config()
        config.log = None
        config.log_dir = ""
        config.dataset.datasets_root = ""
        config.outputs_path = ""
        path = self.tmp_path / "cfg" / "no_logs_folder.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.module.ConfigLoader.save_to_yaml(config, str(path))
        return path

    def mark_early_output(self, stdout_text: str, stderr_text: str) -> None:
        """Make the argument dump (after parsing, before resolving the PipelineConfig) write one line to fds 1 and 2."""
        original = self.module.ChampollionPipeline.print_args

        def _print_args(builder):
            os.write(1, f"{stdout_text}\n".encode())
            os.write(2, f"{stderr_text}\n".encode())
            return original(builder)

        self.monkeypatch.setattr(self.module.ChampollionPipeline, "print_args", _print_args)


@pytest.fixture
def cli(monkeypatch, tmp_path):
    module = _load_cli_module()
    monkeypatch.setattr(module, "init_pipeline_process", lambda *a, **k: logging.getLogger())
    monkeypatch.setattr(module, "check_for_updates", lambda *a, **k: None, raising=False)
    monkeypatch.setattr("champollion_utils.script_builder.check_for_updates", lambda *a, **k: None)
    monkeypatch.setattr("champollion_utils.script_builder.init_process", lambda *a, **k: logging.getLogger())
    c = _Cli(module, monkeypatch, tmp_path)
    monkeypatch.chdir(c.cwd)
    return c


def _assert_one_run_log_in(folder: Path, before: datetime, after: datetime) -> None:
    logs = _run_log_files(folder)
    assert [p.parent for p in logs] == [folder], (
        f"run logs found {[str(p) for p in logs]!r}, expected one {SCRIPT_NAME}_<YYYYmmdd-HHMMSS>.log in {folder}"
    )
    stamp = datetime.strptime(RUN_LOG_NAME.fullmatch(logs[0].name).group(1), STAMP_FORMAT)
    stamp = stamp.replace(tzinfo=before.tzinfo)
    assert before <= stamp <= after, f"stamp {stamp} outside the run window [{before}, {after}]"


# REQ-REFACTOR-BDRABCZUK-46E516AB195C (head REQ-REFACTOR-BDRABCZUK-29DC508C9967)
def test_configless_input_bare_log_writes_run_log_under_datasets_root_derivatives(cli):
    """A config-less T1 input run: <datasets_root> is the root the input and output defaults resolve."""
    stub = cli.stub_orchestrator()
    input_dir = cli.tmp_path / "raw" / "IXI"
    input_dir.mkdir(parents=True)
    (input_dir / "sub-01_T1w.nii.gz").write_bytes(b"")
    before = datetime.now().astimezone().replace(microsecond=0)
    exit_code = cli.run(str(input_dir), "--data-path", str(cli.tmp_path / "data"), "--log")
    after = datetime.now().astimezone()
    assert exit_code == 0
    assert len(stub.configs) == 1, f"the orchestrator got {len(stub.configs)} configs, expected one"
    datasets_root = stub.configs[0].dataset.datasets_root
    assert datasets_root, "the run executes a PipelineConfig with an empty dataset.datasets_root"
    _assert_one_run_log_in(Path(datasets_root) / "derivatives" / ".log", before, after)


# REQ-LOGDEFAULT-BDRABCZUK-A69D001DE54B
def test_bare_log_writes_no_main_run_log_under_working_directory(cli):
    stub = cli.stub_orchestrator()
    datasets_root = cli.tmp_path / "dataset"
    assert cli.run("--datasets-root", str(datasets_root), "--log") == 0
    assert len(stub.configs) == 1, f"the orchestrator got {len(stub.configs)} configs, expected one"
    assert not Path(stub.configs[0].dataset.datasets_root).resolve().is_relative_to(cli.cwd.resolve())
    found = [p.relative_to(cli.cwd).as_posix() for p in _run_log_files(cli.cwd)]
    assert found == [], f"a bare --log wrote the champollion-pipeline run log below the working directory: {found!r}"


def _help_entry(help_text: str, option: str) -> str:
    """The *option* entry of an argparse --help output, its lines joined with single spaces."""
    lines = help_text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.lstrip().startswith(f"{option} ") or line.strip() == option)
    entry = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.strip() or line.lstrip().startswith("-"):
            break
        entry.append(line)
    return " ".join(" ".join(entry).split())


# REQ-LOGDEFAULT-BDRABCZUK-67FE6737E9EE
def test_help_log_entry_names_datasets_root_derivatives_log(cli, monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit) as exc:
        cli.run("--help")
    assert exc.value.code == 0
    entry = _help_entry(capsys.readouterr().out, "--log")
    assert HELP_RUN_LOG in entry, f"the --log help entry does not give {HELP_RUN_LOG}: {entry!r}"
    assert "./.log" not in entry, f"the --log help entry still gives ./.log: {entry!r}"


# ---- Q1: a bare --log with no datasets root ----


def test_bare_log_without_datasets_root_exits_2_before_any_stage(cli):
    stub = cli.stub_orchestrator()
    status = cli.status("--config", str(cli.config_without_datasets_root()), "--log")
    assert status == 2, f"a bare --log with an empty dataset.datasets_root exited with status {status!r}, expected 2"
    assert stub.runs == 0, f"the orchestrator ran {stub.runs} times before the refusal"


def test_bare_log_without_datasets_root_logs_one_error_naming_log_path(cli, caplog):
    cli.stub_orchestrator()
    with caplog.at_level(logging.ERROR):
        cli.status("--config", str(cli.config_without_datasets_root()), "--log")
    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert len(errors) == 1, f"expected one ERROR record, found {errors!r}"
    assert "--log <PATH>" in errors[0], f"the ERROR record does not name --log <PATH>: {errors[0]!r}"


# ---- No .log folder in the working directory without --log ----


def test_run_without_log_creates_no_log_folder_under_working_directory(cli):
    stub = cli.stub_orchestrator()
    datasets_root = cli.tmp_path / "dataset"
    assert cli.run("--datasets-root", str(datasets_root)) == 0
    assert len(stub.configs) == 1, f"the orchestrator got {len(stub.configs)} configs, expected one"
    config = stub.configs[0]
    assert config.log_dir == "", f"log_dir {config.log_dir!r} is set; this case needs it empty"
    assert config.dataset.datasets_root, "the run executes a PipelineConfig with an empty dataset.datasets_root"
    assert not Path(config.dataset.datasets_root).resolve().is_relative_to(cli.cwd.resolve())
    found = sorted(p.relative_to(cli.cwd).as_posix() for p in cli.cwd.rglob(".log"))
    assert found == [], f"a run without --log created .log folders below the working directory: {found!r}"


# ---- Q3: the output written before the PipelineConfig is resolved reaches the run log ----


def _the_run_log(stub) -> Path:
    assert len(stub.configs) == 1, f"the orchestrator got {len(stub.configs)} configs, expected one"
    logs = _run_log_files(Path(stub.configs[0].dataset.datasets_root) / "derivatives" / ".log")
    assert len(logs) == 1, f"expected one {SCRIPT_NAME}_<YYYYmmdd-HHMMSS>.log, found {[str(p) for p in logs]!r}"
    return logs[0]


def test_bare_log_run_log_holds_output_written_before_config_resolution(cli):
    stub = cli.stub_orchestrator()
    cli.mark_early_output("EARLY-STDOUT-LINE-1f3a", "EARLY-STDERR-LINE-9c2e")
    assert cli.status("--datasets-root", str(cli.tmp_path / "dataset"), "--log") == 0
    text = _the_run_log(stub).read_text(encoding="utf-8", errors="replace")
    missing = [line for line in ("EARLY-STDOUT-LINE-1f3a", "EARLY-STDERR-LINE-9c2e") if line not in text]
    assert missing == [], f"the run log lacks the output written before the PipelineConfig was resolved: {missing!r}"


def test_bare_log_run_leaves_no_run_log_text_in_temporary_directory(cli, monkeypatch):
    temporary = cli.tmp_path / "tmp"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    stub = cli.stub_orchestrator()
    cli.mark_early_output("SPOOL-STDOUT-LINE-77b0", "SPOOL-STDERR-LINE-04d8")
    assert cli.status("--datasets-root", str(cli.tmp_path / "dataset"), "--log") == 0
    assert "SPOOL-STDERR-LINE-04d8" in _the_run_log(stub).read_text(encoding="utf-8", errors="replace")
    left = [
        p.relative_to(temporary).as_posix()
        for p in sorted(temporary.rglob("*"))
        if p.is_file() and b"SPOOL-STDERR-LINE-04d8" in p.read_bytes()
    ]
    assert left == [], f"files holding run log text were left in the temporary directory: {left!r}"


# ---- Mid-run move of the spool (user decision 2026-12-17 18:20) ----

_POLL_SECONDS = 10.0


def _run_log_text_once_it_holds(folder: Path, lines: tuple[str, ...]) -> str:
    """The text of the run logs in *folder* once it holds every one of *lines*, else after _POLL_SECONDS.

    The run log capture copies fds 1 and 2 to the file from reader threads, so a line reaches it a moment later.
    """
    deadline = time.monotonic() + _POLL_SECONDS
    while True:
        text = "".join(p.read_text(encoding="utf-8", errors="replace") for p in _run_log_files(folder))
        if all(line in text for line in lines) or time.monotonic() > deadline:
            return text
        time.sleep(0.05)


# REQ-LOGDEFAULT-BDRABCZUK-57571F869E6C
def test_bare_log_run_log_holds_early_output_while_first_stage_runs(cli):
    """REQ: while the first stage runs, the run log already holds what was written to fds 1 and 2 before it."""
    stub = cli.stub_orchestrator()
    cli.mark_early_output("MIDRUN-STDOUT-LINE-5a61", "MIDRUN-STDERR-LINE-e3b7")
    expected = ("MIDRUN-STDOUT-LINE-5a61", "MIDRUN-STDERR-LINE-e3b7", "MIDRUN-SETUP-LINE-c48d")
    seen: dict[str, str] = {}

    def _init(orchestrator, config):
        _StubOrchestrator.__init__(orchestrator, config)
        os.write(2, b"MIDRUN-SETUP-LINE-c48d\n")

    def _run(orchestrator) -> int:
        type(orchestrator).runs += 1
        logs = Path(type(orchestrator).configs[-1].dataset.datasets_root) / "derivatives" / ".log"
        seen["text"] = _run_log_text_once_it_holds(logs, expected)
        return 0

    stub.__init__ = _init
    stub.run = _run
    assert cli.status("--datasets-root", str(cli.tmp_path / "dataset"), "--log") == 0
    assert stub.runs == 1, f"the first stage ran {stub.runs} times, expected once"
    missing = [line for line in expected if line not in seen["text"]]
    assert missing == [], f"while the first stage ran, the run log lacked the earlier output: {missing!r}"


# ---- EDGE: no --log, no log_dir, no datasets root, no outputs_path (user decision 2026-12-17 18:01) ----


# REQ-LOGDEFAULT-BDRABCZUK-2ADF32AB7BC3
def test_run_without_any_logs_folder_exits_2_before_any_stage(cli):
    stub = cli.stub_orchestrator()
    status = cli.status("--config", str(cli.config_without_logs_folder()))
    assert status == 2, f"a run with no logs folder exited with status {status!r}, expected 2"
    assert stub.runs == 0, f"the orchestrator ran {stub.runs} times before the refusal"


# REQ-LOGDEFAULT-BDRABCZUK-DE3A56BA6938
def test_run_without_any_logs_folder_logs_one_error_naming_the_remedies(cli, caplog):
    cli.stub_orchestrator()
    with caplog.at_level(logging.ERROR):
        cli.status("--config", str(cli.config_without_logs_folder()))
    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert len(errors) == 1, f"expected one ERROR record, found {errors!r}"
    missing = [text for text in ("--log <PATH>", "log_dir", "datasets_root") if text not in errors[0]]
    assert missing == [], f"the ERROR record does not name {missing!r}: {errors[0]!r}"


# REQ-LOGDEFAULT-BDRABCZUK-79BA7706EA38
def test_run_without_any_logs_folder_creates_no_file_under_working_directory(cli):
    cli.stub_orchestrator()
    cli.status("--config", str(cli.config_without_logs_folder()))
    found = sorted(p.relative_to(cli.cwd).as_posix() for p in cli.cwd.rglob("*") if p.is_file())
    assert found == [], f"a run with no logs folder wrote below the working directory: {found!r}"


# ---- --log DIR with no log_dir, datasets root or outputs_path: no refusal (user decision 2026-12-17 18:20) ----


# REQ-LOGDEFAULT-BDRABCZUK-C41D81BC101F
def test_log_dir_option_without_other_logs_folder_starts_the_first_stage(cli):
    stub = cli.stub_orchestrator()
    status = cli.status("--config", str(cli.config_without_logs_folder()), "--log", str(cli.tmp_path / "run_logs"))
    assert status == 0, f"a --log DIR run with no other logs folder exited with status {status!r}, expected 0"
    assert stub.runs == 1, f"the first stage ran {stub.runs} times, expected once"
    config = stub.configs[0]
    assert (config.log_dir, config.dataset.datasets_root, config.outputs_path) == ("", "", ""), (
        "the run executes a PipelineConfig with a log_dir, datasets_root or outputs_path; this case needs all empty"
    )
