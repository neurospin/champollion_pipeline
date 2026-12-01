"""run_status.json: the machine-readable run status file of champollion-pipeline (TASK-GUI-BDRABCZUK-B200DB65B59A).

The batch GUI reads a run only through its command line and the files it publishes, never through imports or MCP
(user decision, epic TASK-GUI-BDRABCZUK-14FA5EBB683F). These tests hold the same contract: each one starts
champollion-pipeline in a separate Python process and reads the run_status.json file that process writes in its
outputs_path folder, while the run waits inside a stage and after it ends.

The child process runs ``champollion_pipeline.cli.main()`` with the orchestrator's stage registry replaced by test
stages (no BrainVISA, cortical_tiles or champollion_V1 code): each test stage drops an ``entered_<stage>`` file when it
starts, can wait for a ``release_<stage>`` file, then ends with the outcome the test planned (exit code 0, 3 or 1, or a
failed validation). The update check is turned off in the child.
"""

import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from champollion_pipeline.run_status import RunStatusFile

REPO_ROOT = Path(__file__).resolve().parent.parent
STATUS_FILE = "run_status.json"

# Three stages the sequential mode runs in this order (registry order; their dependencies are not enabled).
STAGE_A = "run_cortical_tiles"
STAGE_B = "generate_champollion_config"
STAGE_C = "put_together_embeddings"
STAGES = (STAGE_A, STAGE_B, STAGE_C)

# Seconds a test waits for the child to reach a stage or to end; generous for a loaded machine.
WAIT_SECONDS = 120
# Tolerance, in seconds, between a time written in the file and a time the test measured.
CLOCK_SLACK = timedelta(seconds=2)

_DRIVER = r"""
import json
import os
import sys
import time

from champollion_pipeline import cli
from champollion_pipeline._stage_base import StageResult

PLAN = json.loads(os.environ["RUN_STATUS_TEST_PLAN"])
SIGNALS = os.environ["RUN_STATUS_TEST_SIGNALS"]
EXIT_CODES = {"ok": 0, "partial": 3, "fail": 1}


class TestStage:
    def __init__(self, name, config, logger):
        self.name = name
        self.plan = PLAN.get(name, {})

    def validate(self):
        return self.plan.get("outcome") != "invalid"

    def subject_input_dir(self):
        return None

    def index_input_dirs(self):
        return []

    def required_file_patterns(self):
        return []

    def output_dir(self):
        return None

    def execute(self):
        open(os.path.join(SIGNALS, "entered_" + self.name), "w").close()
        if self.plan.get("block"):
            release = os.path.join(SIGNALS, "release_" + self.name)
            deadline = time.monotonic() + 300
            while not os.path.exists(release) and time.monotonic() < deadline:
                time.sleep(0.02)
        code = EXIT_CODES[self.plan.get("outcome", "ok")]
        return StageResult(self.name, code in (0, 3), "test stage", return_code=code, partial=code == 3)


cli.PipelineOrchestrator.STAGE_REGISTRY = {name: TestStage for name in cli.PipelineOrchestrator.STAGE_REGISTRY}
cli.check_for_updates = lambda *args, **kwargs: None
streaming_status = os.environ.get("RUN_STATUS_TEST_STREAMING_STATUS")
if streaming_status is not None:
    from champollion_pipeline.streaming import runner

    runner.run_parallel_pipeline = lambda *args, **kwargs: int(streaming_status)
sys.exit(cli.main())
"""


class PipelineRun:
    """One champollion-pipeline child process run with test stages, and the files it writes."""

    def __init__(self, tmp_path: Path) -> None:
        self.outputs = tmp_path / "outputs"
        self.signals = tmp_path / "signals"
        self.work = tmp_path / "work"
        for folder in (self.outputs, self.signals, self.work):
            folder.mkdir()
        self.args: list[str] = []
        self.process: subprocess.Popen | None = None
        self.started = datetime.now().astimezone()

    @property
    def status_path(self) -> Path:
        return self.outputs / STATUS_FILE

    def start(self, plan=None, extra_args=(), streaming_status=None) -> "PipelineRun":
        """Start the child on STAGES (sequential mode) or, with extra_args, on those arguments instead."""
        self.args = list(extra_args) or ["--stages", *STAGES]
        self.args += ["--outputs-path", str(self.outputs)]
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN" and not k.startswith("CHAMPOLLION_")}
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT / "src"), env.get("PYTHONPATH")) if p)
        env["RUN_STATUS_TEST_PLAN"] = json.dumps(plan or {})
        env["RUN_STATUS_TEST_SIGNALS"] = str(self.signals)
        if streaming_status is not None:
            env["RUN_STATUS_TEST_STREAMING_STATUS"] = str(streaming_status)
        self.started = datetime.now().astimezone()
        self.process = subprocess.Popen(
            [sys.executable, "-c", _DRIVER, *self.args],
            cwd=str(self.work),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        return self

    def wait_entered(self, stage: str) -> None:
        """Wait until the test stage named stage has started executing in the child."""
        marker = self.signals / f"entered_{stage}"
        deadline = time.monotonic() + WAIT_SECONDS
        while not marker.exists():
            if self.process.poll() is not None:
                pytest.fail(f"champollion-pipeline exited {self.process.returncode} before {stage}: {self._stderr()}")
            if time.monotonic() > deadline:
                pytest.fail(f"stage {stage} did not start within {WAIT_SECONDS} s")
            time.sleep(0.02)

    def release(self, stage: str) -> None:
        (self.signals / f"release_{stage}").touch()

    def finish(self) -> int:
        """Release every stage, wait for the child to exit and return its exit status."""
        for stage in STAGES:
            self.release(stage)
        try:
            return self.process.wait(timeout=WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            self.process.kill()
            pytest.fail(f"champollion-pipeline did not exit within {WAIT_SECONDS} s")

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            for stage in STAGES:
                self.release(stage)
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def status(self) -> dict:
        """The parsed run_status.json; a failed assertion when the file is missing."""
        assert self.status_path.is_file(), f"no {STATUS_FILE} in the outputs_path folder {self.outputs}"
        return json.loads(self.status_path.read_text(encoding="utf-8"))

    def _stderr(self) -> str:
        return self.process.stderr.read()[-2000:] if self.process.stderr else ""


@pytest.fixture
def pipeline_run(tmp_path):
    run = PipelineRun(tmp_path)
    yield run
    run.stop()


def _completed_status(run: PipelineRun, plan=None) -> tuple[dict, int]:
    """Run the child to its end with plan; return the final run_status.json and the exit status."""
    run.start(plan)
    exit_status = run.finish()
    return run.status(), exit_status


def _stage_entry(status: dict, stage: str) -> dict:
    entries = [entry for entry in status.get("stages", []) if entry.get("name") == stage]
    assert len(entries) == 1, f"{STATUS_FILE} stages key holds {len(entries)} entries named {stage}: {status}"
    return entries[0]


def _offset_time(value) -> datetime:
    """The ISO 8601 date-time value; a failed assertion when it is not one or carries no UTC offset."""
    assert isinstance(value, str), f"time value {value!r} is not a string"
    parsed = datetime.fromisoformat(value)
    assert parsed.tzinfo is not None and parsed.utcoffset() is not None, f"time {value!r} carries no UTC offset"
    return parsed


def _within(moment: datetime, start: datetime, end: datetime) -> bool:
    return start - CLOCK_SLACK <= moment <= end + CLOCK_SLACK


# ====================== The file and the run ======================


@pytest.mark.integration
def test_status_file_written_before_first_stage(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-73C1FF0A19A4, REQ-RUNSTATUS-BDRABCZUK-6E1BC77FFBFD."""
    pipeline_run.start({STAGE_A: {"block": True}})
    pipeline_run.wait_entered(STAGE_A)
    assert pipeline_run.status_path.is_file(), (
        f"no {STATUS_FILE} in the outputs_path folder while the first stage {STAGE_A} runs"
    )


@pytest.mark.integration
def test_schema_version_is_one(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-5243272137D0."""
    status, _ = _completed_status(pipeline_run)
    assert isinstance(status, dict), f"{STATUS_FILE} holds {type(status).__name__}, not a JSON object"
    version = status.get("schema_version")
    assert type(version) is int and version == 1, f"schema_version is {version!r}, expected the integer 1"


@pytest.mark.integration
def test_identity_keys_name_the_process(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-91BB3FE1B841."""
    status, _ = _completed_status(pipeline_run)
    assert status.get("argv") == ["-c", *pipeline_run.args], f"argv is {status.get('argv')!r}"
    assert status.get("host") == socket.gethostname(), f"host is {status.get('host')!r}"
    assert status.get("pid") == pipeline_run.process.pid, f"pid is {status.get('pid')!r}"


@pytest.mark.integration
def test_run_started_at_is_iso_time_with_offset(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-4AFE0BF1CAEA."""
    pipeline_run.start({STAGE_A: {"block": True}})
    pipeline_run.wait_entered(STAGE_A)
    started_at = _offset_time(pipeline_run.status().get("started_at"))
    assert _within(started_at, pipeline_run.started, datetime.now().astimezone()), (
        f"started_at {started_at} is not the start time of the run (started {pipeline_run.started})"
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        pytest.param({}, 0, id="stages-completed"),
        pytest.param({STAGE_B: {"outcome": "partial"}}, 3, id="stage-partial"),
        pytest.param({STAGE_B: {"outcome": "fail"}}, 1, id="stage-failed"),
    ],
)
def test_exit_status_equals_process_exit_status(pipeline_run, plan, expected):
    """REQ-RUNSTATUS-BDRABCZUK-698717D41C43, REQ-RUNSTATUS-BDRABCZUK-6E1BC77FFBFD."""
    status, exit_status = _completed_status(pipeline_run, plan)
    assert exit_status == expected, f"champollion-pipeline exited {exit_status}, expected {expected}"
    assert "exit_status" in status, f"{STATUS_FILE} has no exit_status key: {status}"
    assert status["exit_status"] == exit_status, (
        f"exit_status is {status['exit_status']!r}, the process exited {exit_status}"
    )


@pytest.mark.integration
def test_run_ended_at_set_when_run_ends(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-9EF5F6033D70."""
    status, _ = _completed_status(pipeline_run)
    ended = datetime.now().astimezone()
    ended_at = _offset_time(status.get("ended_at"))
    started_at = _offset_time(status.get("started_at"))
    assert started_at <= ended_at, f"ended_at {ended_at} is before started_at {started_at}"
    assert _within(ended_at, pipeline_run.started, ended), f"ended_at {ended_at} is not the end time of the run"


@pytest.mark.integration
def test_exit_status_null_while_running(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-1F90DFF38853."""
    pipeline_run.start({STAGE_A: {"block": True}})
    pipeline_run.wait_entered(STAGE_A)
    status = pipeline_run.status()
    assert "exit_status" in status, f"{STATUS_FILE} has no exit_status key while the run runs: {status}"
    assert status["exit_status"] is None, f"exit_status is {status['exit_status']!r} while the run runs"


# ====================== One entry per enabled stage ======================


@pytest.mark.integration
def test_stages_list_enabled_stages_in_run_order(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-5C9564043BB6: --stages names them out of order; the run still runs A, B, C."""
    pipeline_run.start(extra_args=["--stages", STAGE_C, STAGE_A, STAGE_B])
    pipeline_run.finish()
    entered = sorted(STAGES, key=lambda s: (pipeline_run.signals / f"entered_{s}").stat().st_mtime_ns)
    names = [entry.get("name") for entry in pipeline_run.status().get("stages", [])]
    assert names == list(STAGES) == entered, f"stages names {names}, run order {entered}"


@pytest.mark.integration
def test_stage_not_started_is_pending(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-4E2B5B7FF9C4."""
    pipeline_run.start({STAGE_A: {"block": True}})
    pipeline_run.wait_entered(STAGE_A)
    status = pipeline_run.status()
    for stage in (STAGE_B, STAGE_C):
        assert _stage_entry(status, stage).get("state") == "pending", f"{stage} entry: {_stage_entry(status, stage)}"


@pytest.mark.integration
def test_running_stage_state_is_running(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-E1419CB1D442, REQ-RUNSTATUS-BDRABCZUK-6E1BC77FFBFD."""
    pipeline_run.start({STAGE_A: {"block": True}, STAGE_B: {"block": True}})
    pipeline_run.wait_entered(STAGE_A)
    assert _stage_entry(pipeline_run.status(), STAGE_A).get("state") == "running"
    pipeline_run.release(STAGE_A)
    pipeline_run.wait_entered(STAGE_B)
    assert _stage_entry(pipeline_run.status(), STAGE_B).get("state") == "running"


@pytest.mark.integration
def test_stage_started_at_set_when_stage_starts(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-66C0C78C34D5."""
    pipeline_run.start({STAGE_A: {"block": True}, STAGE_B: {"block": True}})
    pipeline_run.wait_entered(STAGE_A)
    pipeline_run.release(STAGE_A)
    released = datetime.now().astimezone()
    pipeline_run.wait_entered(STAGE_B)
    started_at = _offset_time(_stage_entry(pipeline_run.status(), STAGE_B).get("started_at"))
    assert _within(started_at, released, datetime.now().astimezone()), (
        f"{STAGE_B} started_at {started_at} is not the time {STAGE_B} started (after {released})"
    )


# ====================== The state, exit code and end time of an ended stage ======================


@pytest.mark.integration
def test_stage_exit_0_is_completed(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-17F3F2D03AC7."""
    status, _ = _completed_status(pipeline_run)
    for stage in STAGES:
        assert _stage_entry(status, stage).get("state") == "completed", f"{stage} entry: {_stage_entry(status, stage)}"


@pytest.mark.integration
def test_stage_exit_3_is_partial(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-0B3921403354."""
    status, _ = _completed_status(pipeline_run, {STAGE_B: {"outcome": "partial"}})
    assert _stage_entry(status, STAGE_B).get("state") == "partial", f"{STAGE_B} entry: {_stage_entry(status, STAGE_B)}"


@pytest.mark.integration
@pytest.mark.parametrize("outcome", ["fail", "invalid"], ids=["exit-code-1", "validation-failed"])
def test_failed_stage_is_failed(pipeline_run, outcome):
    """REQ-RUNSTATUS-BDRABCZUK-6E56A7E188E3."""
    status, _ = _completed_status(pipeline_run, {STAGE_B: {"outcome": outcome}})
    assert _stage_entry(status, STAGE_B).get("state") == "failed", f"{STAGE_B} entry: {_stage_entry(status, STAGE_B)}"


@pytest.mark.integration
@pytest.mark.parametrize(("outcome", "code"), [("ok", 0), ("partial", 3), ("fail", 1)])
def test_stage_exit_code_recorded(pipeline_run, outcome, code):
    """REQ-RUNSTATUS-BDRABCZUK-EC9AED7847B5."""
    status, _ = _completed_status(pipeline_run, {STAGE_B: {"outcome": outcome}})
    entry = _stage_entry(status, STAGE_B)
    assert "exit_code" in entry and type(entry["exit_code"]) is int, f"{STAGE_B} entry: {entry}"
    assert entry["exit_code"] == code, f"{STAGE_B} exit_code is {entry['exit_code']}, the stage ended with {code}"


@pytest.mark.integration
def test_stage_ended_at_set_when_stage_ends(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-58660A2DB0D3."""
    pipeline_run.start({STAGE_A: {"block": True}, STAGE_B: {"block": True}})
    pipeline_run.wait_entered(STAGE_A)
    pipeline_run.release(STAGE_A)
    released = datetime.now().astimezone()
    pipeline_run.wait_entered(STAGE_B)
    entry = _stage_entry(pipeline_run.status(), STAGE_A)
    ended_at = _offset_time(entry.get("ended_at"))
    assert _offset_time(entry.get("started_at")) <= ended_at, f"{STAGE_A} entry: {entry}"
    assert _within(ended_at, released, datetime.now().astimezone()), (
        f"{STAGE_A} ended_at {ended_at} is not the time {STAGE_A} ended (released {released})"
    )


@pytest.mark.integration
def test_stages_after_stop_are_skipped(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-9D44E8B598BA: --stop-on-error (the default) stops the run at the failed stage A."""
    status, _ = _completed_status(pipeline_run, {STAGE_A: {"outcome": "fail"}})
    assert not (pipeline_run.signals / f"entered_{STAGE_B}").exists(), "the run started a stage after the stop"
    for stage in (STAGE_B, STAGE_C):
        assert _stage_entry(status, stage).get("state") == "skipped", f"{stage} entry: {_stage_entry(status, stage)}"


# ====================== Heartbeat and atomic rewrite ======================


@pytest.mark.integration
def test_heartbeat_at_is_time_of_write(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-D5CFA43882BC: while a stage runs and after the run ends."""
    pipeline_run.start({STAGE_A: {"block": True}})
    pipeline_run.wait_entered(STAGE_A)
    _assert_heartbeat_is_write_time(pipeline_run)
    pipeline_run.finish()
    _assert_heartbeat_is_write_time(pipeline_run)


def _assert_heartbeat_is_write_time(run: PipelineRun) -> None:
    status = run.status()
    written = datetime.fromtimestamp(run.status_path.stat().st_mtime).astimezone()
    heartbeat_at = _offset_time(status.get("heartbeat_at"))
    assert abs(heartbeat_at - written) <= CLOCK_SLACK, (
        f"heartbeat_at {heartbeat_at} is not the time {STATUS_FILE} was written ({written})"
    )


@pytest.mark.integration
def test_rewrite_replaces_file_atomically(pipeline_run):
    """REQ-RUNSTATUS-BDRABCZUK-F549AB229EE4: a reader of the previous file keeps the previous complete document."""
    pipeline_run.start({STAGE_A: {"block": True}, STAGE_B: {"block": True}})
    pipeline_run.wait_entered(STAGE_A)
    assert pipeline_run.status_path.is_file(), f"no {STATUS_FILE} while {STAGE_A} runs"
    with pipeline_run.status_path.open(encoding="utf-8") as previous:
        pipeline_run.release(STAGE_A)
        pipeline_run.wait_entered(STAGE_B)
        current = pipeline_run.status()
        assert _stage_entry(current, STAGE_A).get("state") == "completed", f"{STAGE_A} entry: {current}"
        kept = json.loads(previous.read())
    assert _stage_entry(kept, STAGE_A).get("state") == "running", (
        f"the file open before the rewrite changed under its reader: {kept}"
    )


# ====================== Streaming mode ======================


@pytest.mark.integration
@pytest.mark.parametrize("expected", [0, 1])
def test_streaming_run_writes_exit_status(pipeline_run, expected):
    """REQ-RUNSTATUS-BDRABCZUK-481D767959B7."""
    pipeline_run.start(extra_args=["--mode", "streaming", "--embeddings-only"], streaming_status=expected)
    exit_status = pipeline_run.finish()
    assert exit_status == expected, f"champollion-pipeline exited {exit_status}, expected {expected}"
    status = pipeline_run.status()
    assert "exit_status" in status, f"{STATUS_FILE} has no exit_status key: {status}"
    assert status["exit_status"] == exit_status, f"exit_status is {status['exit_status']!r}, exited {exit_status}"


# ====================== Secrets on the command line ======================
#
# These tests build RunStatusFile in this process with a fake argv (caller decision for the hazard
# HAZ-RUNSTATUS-BDRABCZUK-24F295228A3B), instead of reading a child process's file.

_PLAIN_ARGS = ["main.py", "--stages", STAGE_A, "--outputs-path", "/data/out"]


@pytest.mark.parametrize(
    ("secret_args", "redacted_args"),
    [
        pytest.param(["--hf-token", "hf_abc123"], ["--hf-token", "***"], id="token-next-argument"),
        pytest.param(["--hf-token=hf_abc123"], ["--hf-token=***"], id="token-equals-sign"),
        pytest.param(["--client-secret", "s3cr3t"], ["--client-secret", "***"], id="secret-next-argument"),
        pytest.param(["--DB_PASSWORD=pa55"], ["--DB_PASSWORD=***"], id="password-upper-case-equals-sign"),
        pytest.param(["--api-Key", "k-42"], ["--api-Key", "***"], id="key-mixed-case-next-argument"),
        pytest.param(["--hf-token", "hf_abc123", "--api_key=k-42"], ["--hf-token", "***", "--api_key=***"], id="two"),
    ],
)
def test_argv_redacts_secret_option_values(tmp_path, secret_args, redacted_args):
    """REQ-RUNSTATUS-BDRABCZUK-DFE8FBBCA777: the value of an option named with token, secret, password or key, any
    letter case, is written as ***; the other arguments stay unchanged."""
    argv = [*_PLAIN_ARGS[:3], *secret_args, *_PLAIN_ARGS[3:]]
    run_status = RunStatusFile(argv)
    run_status.open(tmp_path, [STAGE_A])
    written = json.loads((tmp_path / STATUS_FILE).read_text(encoding="utf-8"))
    expected = [*_PLAIN_ARGS[:3], *redacted_args, *_PLAIN_ARGS[3:]]
    assert written.get("argv") == expected, f"argv is {written.get('argv')!r}, expected {expected!r}"


@pytest.mark.parametrize("flag", ["--use-token", "--Api-Key"], ids=["token", "key-mixed-case"])
def test_argv_keeps_secret_option_given_last(tmp_path, flag):
    """REQ-RUNSTATUS-BDRABCZUK-DEEAEB5BA7E9: an option named with token, secret, password or key, written without =,
    as the last argument has no value: nothing is replaced and argv ends with that option unchanged."""
    argv = [*_PLAIN_ARGS, flag]
    run_status = RunStatusFile(argv)
    run_status.open(tmp_path, [STAGE_A])
    written = json.loads((tmp_path / STATUS_FILE).read_text(encoding="utf-8"))
    assert written.get("argv") == argv, f"argv is {written.get('argv')!r}, expected {argv!r}"


@pytest.mark.parametrize("flag", ["--use-token", "--no-PASSWORD"], ids=["token", "password-upper-case"])
def test_argv_keeps_argument_after_valueless_secret_option(tmp_path, flag):
    """REQ-RUNSTATUS-BDRABCZUK-5353E400EDCF: an option named with token, secret, password or key followed by an
    argument starting with - has no value: that next argument is written unchanged."""
    argv = [*_PLAIN_ARGS[:1], flag, *_PLAIN_ARGS[1:]]
    run_status = RunStatusFile(argv)
    run_status.open(tmp_path, [STAGE_A])
    written = json.loads((tmp_path / STATUS_FILE).read_text(encoding="utf-8"))
    assert written.get("argv") == argv, f"argv is {written.get('argv')!r}, expected {argv!r}"
