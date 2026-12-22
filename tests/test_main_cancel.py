"""Cancel of a champollion-pipeline run by SIGTERM or SIGINT (TASK-GUI-BDRABCZUK-D517780B60E1).

The batch GUI, or a remote ssh cancel, sends SIGTERM (or SIGINT) to the pid that run_status.json names. The run must
then leave no orphan stage process, touch no other process of the user, and leave a run_status.json that no reader
takes for a running run. Each test starts champollion-pipeline in a separate Python process, in its own process group,
with the orchestrator's stage registry replaced by test stages (no BrainVISA, cortical_tiles or champollion_V1 code).
The first test stage starts a stage process tree: a child process in the process group of champollion-pipeline and a
grandchild in a new session, both sleeping. It then drops ``entered_<stage>`` and waits for ``release_<stage>``; the
test sends the signal while it waits.

Every process a test starts carries a per-test marker in its command line; the cleanup kills only processes whose
command line holds that marker, so no other process of the user is touched even when a test fails.
"""

import contextlib
import json
import os
import signal
import subprocess
import sys
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tests.run_status_file_helpers import offset_time, stage_entry
from tests.staged_child_process import WAIT_SECONDS, StagedChildProcess

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc: Linux only")  # noqa: V107

REPO_ROOT = Path(__file__).resolve().parent.parent
STATUS_FILE = "run_status.json"
TREE_PIDS_FILE = "tree_pids"

# Two stages the sequential mode runs in this order (registry order; their dependencies are not enabled).
STAGE_A = "run_cortical_tiles"
STAGE_B = "generate_champollion_config"
STAGES = (STAGE_A, STAGE_B)

# Tolerance, in seconds, between a time written in the file and a time the test measured.
CLOCK_SLACK = timedelta(seconds=2)

# Seconds the stage process tree and the non-descendant process sleep when nothing ends them.
SLEEP_SECONDS = 600

# Bytes of a new file under the data folder read to tell whether the test's child wrote it.
ATTRIBUTION_READ_BYTES = 1 << 20

# Run by the first test stage: a child process that starts a grandchild in a new session, publishes both process
# IDs, then sleeps. The grandchild runs this same script with a fifth argument. Arguments: the signals folder, the test
# marker, the sleep in seconds and "trap" (or "plain"). With "trap", each of the two processes catches every
# terminating signal it can catch, drops ``caught_<pid>_<signal number>`` and keeps sleeping: only SIGKILL ends it.
_TREE = r"""
import os
import signal
import subprocess
import sys
import time

signals, mark, seconds, trap = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
TRAPPED = (
    signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT,
    signal.SIGUSR1, signal.SIGUSR2, signal.SIGALRM, signal.SIGABRT,
)


def caught(signum, frame):
    open(os.path.join(signals, f"caught_{os.getpid()}_{signum}"), "w").close()


if trap == "trap":
    for signum in TRAPPED:
        signal.signal(signum, caught)
if len(sys.argv) > 5:
    time.sleep(int(seconds))
    sys.exit(0)
grandchild = subprocess.Popen(
    [sys.executable, "-c", os.environ["CANCEL_TEST_TREE"], signals, mark, seconds, trap, "grandchild"],
    start_new_session=True,
)
tmp = os.path.join(signals, "tree_pids.tmp")
with open(tmp, "w") as handle:
    handle.write(f"{os.getpid()} {grandchild.pid}")
os.replace(tmp, os.path.join(signals, "tree_pids"))
time.sleep(int(seconds))
"""

_DRIVER = r"""
import json
import os
import signal
import subprocess
import sys
import time

from champollion_pipeline import cli
from champollion_pipeline._stage_base import StageResult

# A process started from a test runner may inherit SIGINT ignored; a user's shell starts it with the default handler.
signal.signal(signal.SIGINT, signal.default_int_handler)

PLAN = json.loads(os.environ["CANCEL_TEST_PLAN"])
SIGNALS = os.environ["CANCEL_TEST_SIGNALS"]
MARK = os.environ["CANCEL_TEST_MARK"]
TREE = os.environ["CANCEL_TEST_TREE"]
SLEEP = os.environ["CANCEL_TEST_SLEEP"]


class TestStage:
    def __init__(self, name, config, logger):
        self.name = name
        self.plan = PLAN.get(name, {})

    def validate(self):
        return True

    def subject_input_dir(self):
        return None

    def index_input_dirs(self):
        return []

    def required_file_patterns(self):
        return []

    def output_dir(self):
        return None

    def execute(self):
        if self.plan.get("tree"):
            subprocess.Popen(
                [sys.executable, "-c", TREE, SIGNALS, MARK, SLEEP, "trap" if self.plan.get("trap") else "plain"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            pids = os.path.join(SIGNALS, "tree_pids")
            deadline = time.monotonic() + 60
            while not os.path.exists(pids) and time.monotonic() < deadline:
                time.sleep(0.02)
        open(os.path.join(SIGNALS, "entered_" + self.name), "w").close()
        if self.plan.get("block"):
            release = os.path.join(SIGNALS, "release_" + self.name)
            deadline = time.monotonic() + 300
            while not os.path.exists(release) and time.monotonic() < deadline:
                time.sleep(0.02)
        return StageResult(self.name, True, "test stage", return_code=0, partial=False)


cli.PipelineOrchestrator.STAGE_REGISTRY = {name: TestStage for name in cli.PipelineOrchestrator.STAGE_REGISTRY}
cli.check_for_updates = lambda *args, **kwargs: None
sys.exit(cli.main())
"""


def _new_process_group() -> None:
    """preexec_fn: put the child in a process group of its own, in the session of the test runner."""
    os.setpgid(0, 0)


def _marked_alive(pid: int, mark: str) -> bool:
    """True when the process pid runs (not a zombie) and its command line holds mark."""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    state = stat.rsplit(")", 1)[1].split()[0]
    return mark.encode() in cmdline and state not in ("Z", "X")


def _kill_marked(pid: int, mark: str) -> None:
    """SIGKILL the process pid only when it still runs with mark in its command line."""
    if _marked_alive(pid, mark):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


class CancelRun(StagedChildProcess):
    """One champollion-pipeline child process with test stages, cancelled by a signal while its first stage runs."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.outputs = tmp_path / "outputs"
        self.signals = tmp_path / "signals"
        self.work = tmp_path / "work"
        self.data = tmp_path / "data"
        for folder in (self.outputs, self.signals, self.work, self.data):
            folder.mkdir()
        self.stderr_path = tmp_path / "stderr.txt"
        self.stderr_file = None
        self.mark = f"champollion-cancel-test-{uuid.uuid4().hex}"
        self.process: subprocess.Popen | None = None
        self.bystander: subprocess.Popen | None = None
        self.stages = STAGES
        self.started = datetime.now().astimezone()

    def attribution_tokens(self) -> tuple[bytes, ...]:
        """The per-test tmp_path followed by a separator (so ``..._name1`` never matches ``..._name10``) and the
        per-test marker: a file under the data folder holding one of them was written by this test's child."""
        return (os.fsencode(f"{self.tmp_path}{os.sep}"), self.mark.encode())

    @property
    def status_path(self) -> Path:
        return self.outputs / STATUS_FILE

    def start(self, trap: bool = False) -> "CancelRun":
        """Start the child on STAGES (sequential mode), its first stage starting a process tree and blocking; with
        trap, the processes of that tree catch every terminating signal SIGKILL is not."""
        plan = {STAGE_A: {"tree": True, "block": True, "trap": trap}}
        args = ["--stages", *STAGES, "--outputs-path", str(self.outputs), "--data-path", str(self.data)]
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN" and not k.startswith("CHAMPOLLION_")}
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT / "src"), env.get("PYTHONPATH")) if p)
        env["CANCEL_TEST_PLAN"] = json.dumps(plan)
        env["CANCEL_TEST_SIGNALS"] = str(self.signals)
        env["CANCEL_TEST_MARK"] = self.mark
        env["CANCEL_TEST_TREE"] = _TREE
        env["CANCEL_TEST_SLEEP"] = str(SLEEP_SECONDS)
        self.started = datetime.now().astimezone()
        self.stderr_file = self.stderr_path.open("w")
        self.process = subprocess.Popen(
            [sys.executable, "-c", _DRIVER, *args],
            cwd=str(self.work),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=self.stderr_file,
            preexec_fn=_new_process_group,
        )
        return self

    def start_bystander(self) -> subprocess.Popen:
        """A sleeping process that is not a descendant of champollion-pipeline, in its process group."""
        group = self.process.pid
        self.bystander = subprocess.Popen(
            [sys.executable, "-c", f"import time; time.sleep({SLEEP_SECONDS})", self.mark],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=lambda: os.setpgid(0, group),
        )
        return self.bystander

    def tree_pids(self) -> tuple[int, int]:
        """The process IDs of the stage's child and grandchild."""
        child, grandchild = (self.signals / TREE_PIDS_FILE).read_text().split()
        return int(child), int(grandchild)

    def cancel(self, signum: int) -> int:
        """Send signum to champollion-pipeline while its first stage runs; return its exit status as a shell reports
        it (128 plus the signal number when it ended by a signal)."""
        self.wait_entered(STAGE_A)
        os.kill(self.process.pid, signum)
        try:
            returncode = self.process.wait(timeout=WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            pytest.fail(f"champollion-pipeline did not exit within {WAIT_SECONDS} s of signal {signum}")
        return returncode if returncode >= 0 else 128 - returncode

    def status(self) -> dict:
        """The parsed run_status.json; a failed assertion when the file is missing."""
        assert self.status_path.is_file(), f"no {STATUS_FILE} in the outputs_path folder {self.outputs}"
        return json.loads(self.status_path.read_text(encoding="utf-8"))

    def caught_signals(self) -> list[str]:
        """The ``caught_<pid>_<signal number>`` files the trapping stage process tree dropped."""
        return sorted(path.name for path in self.signals.glob("caught_*"))

    def child_output(self) -> str:
        """The last 2000 characters the child wrote to standard error (read from a file: never blocks)."""
        return self.stderr_path.read_text(errors="replace")[-2000:] if self.stderr_path.is_file() else ""

    def cleanup(self) -> None:
        """End the child, the stage process tree and the bystander, each only when it still carries the marker."""
        self.stop()
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        if (self.signals / TREE_PIDS_FILE).is_file():
            for pid in self.tree_pids():
                _kill_marked(pid, self.mark)
        if self.bystander is not None:
            if self.bystander.poll() is None:
                self.bystander.kill()
            self.bystander.wait()
        if self.stderr_file is not None:
            self.stderr_file.close()


def _data_files() -> set[Path]:
    """Every file under the working tree's data/ folder (git ignores it, so git status cannot show a new one), by
    os.walk: a folder another process removes during the walk is skipped; empty when there is no data/ folder."""
    data = REPO_ROOT / "data"
    if not data.is_dir():
        return set()
    return {Path(folder) / name for folder, _, names in os.walk(data) for name in names}


def _written_by(path: Path, tokens: tuple[bytes, ...]) -> bool:
    """True when the first ATTRIBUTION_READ_BYTES bytes of path hold one of tokens; False when path cannot be read
    (vanished, removed or unreadable)."""
    try:
        with path.open("rb") as handle:
            head = handle.read(ATTRIBUTION_READ_BYTES)
    except OSError:
        return False
    return any(token in head for token in tokens)


def _data_files_of(run: CancelRun, before: set[Path]) -> list[Path]:
    """The files under the data/ folder that are not in before and that run's child wrote, sorted: other processes
    (xdist workers, writers) create files there too, and those hold neither of the run's attribution tokens."""
    tokens = run.attribution_tokens()
    return sorted(path for path in _data_files() - before if _written_by(path, tokens))


@pytest.fixture
def cancel_run(tmp_path):
    before = _data_files()
    run = CancelRun(tmp_path)
    yield run
    run.cleanup()
    created = _data_files_of(run, before)
    assert not created, f"the child process wrote {len(created)} files under {REPO_ROOT / 'data'}, first {created[0]}"


def _check_tree_ended(run: CancelRun, signum: int) -> None:
    run.start()
    run.cancel(signum)
    alive = [pid for pid in run.tree_pids() if _marked_alive(pid, run.mark)]
    assert not alive, (
        f"stage processes {alive} still run after champollion-pipeline exited on signal {signum}: {run.child_output()}"
    )


def _check_sigkill_first(run: CancelRun, signum: int) -> None:
    run.start(trap=True)
    run.cancel(signum)
    alive = [pid for pid in run.tree_pids() if _marked_alive(pid, run.mark)]
    caught = run.caught_signals()
    assert not alive and not caught, (
        f"after signal {signum}: stage processes {alive} still run; stage processes caught {caught} "
        f"(caught_<pid>_<signal number>) before their end, so SIGKILL was not the first signal: {run.child_output()}"
    )


def _check_bystander_spared(run: CancelRun, signum: int) -> None:
    run.start()
    run.wait_entered(STAGE_A)
    bystander = run.start_bystander()
    run.cancel(signum)
    assert bystander.poll() is None, (
        f"non-descendant process {bystander.pid} in the process group of champollion-pipeline ended with "
        f"{bystander.returncode} after champollion-pipeline exited on signal {signum}"
    )


def _check_exit_status(run: CancelRun, signum: int) -> None:
    run.start()
    exit_status = run.cancel(signum)
    written = run.status().get("exit_status")
    assert written == exit_status, (
        f"{STATUS_FILE} exit_status is {written!r} after signal {signum}; the process exit status is {exit_status}"
    )


def _check_documented_exit_status(run: CancelRun, signum: int) -> None:
    run.start()
    exit_status = run.cancel(signum)
    assert exit_status == 128 + signum, (
        f"champollion-pipeline exit status is {exit_status} after signal {signum}, not {128 + signum}: "
        f"{run.child_output()}"
    )


def _check_stage_state(run: CancelRun, signum: int, stage: str, state: str) -> None:
    run.start()
    run.cancel(signum)
    entry = stage_entry(run.status(), stage)
    assert entry.get("state") == state, f"after signal {signum}, {stage} entry is {entry}, state not {state!r}"


def _check_run_end_time(run: CancelRun, signum: int) -> None:
    run.start()
    run.cancel(signum)
    ended = datetime.now().astimezone()
    ended_at = offset_time(run.status().get("ended_at"))
    assert run.started - CLOCK_SLACK <= ended_at <= ended + CLOCK_SLACK, (
        f"{STATUS_FILE} ended_at {ended_at} lies outside the run, {run.started} to {ended}"
    )


# ====================== Stage process tree ======================


@pytest.mark.integration
def test_sigterm_ends_descendant_processes(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-8D9880674255."""
    _check_tree_ended(cancel_run, signal.SIGTERM)


@pytest.mark.integration
def test_sigint_ends_descendant_processes(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-4BCCB43893B0."""
    _check_tree_ended(cancel_run, signal.SIGINT)


@pytest.mark.integration
def test_sigterm_sends_sigkill_first_to_descendants(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-E5FFA24EB132."""
    _check_sigkill_first(cancel_run, signal.SIGTERM)


@pytest.mark.integration
def test_sigint_sends_sigkill_first_to_descendants(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-8FAE4FADDDDB."""
    _check_sigkill_first(cancel_run, signal.SIGINT)


# ====================== Other processes of the user ======================


@pytest.mark.integration
def test_sigterm_spares_non_descendant_process(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-8421349BF110."""
    _check_bystander_spared(cancel_run, signal.SIGTERM)


@pytest.mark.integration
def test_sigint_spares_non_descendant_process(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-CEF4D21A447D."""
    _check_bystander_spared(cancel_run, signal.SIGINT)


# ====================== run_status.json after the signal ======================


@pytest.mark.integration
def test_sigterm_writes_exit_status(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-8E595333575F."""
    _check_exit_status(cancel_run, signal.SIGTERM)


@pytest.mark.integration
def test_sigint_writes_exit_status(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-7E2E6BF5C474."""
    _check_exit_status(cancel_run, signal.SIGINT)


@pytest.mark.integration
def test_sigterm_writes_run_end_time(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-3679BB224B64."""
    _check_run_end_time(cancel_run, signal.SIGTERM)


@pytest.mark.integration
def test_sigint_writes_run_end_time(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-86CFA88D2074."""
    _check_run_end_time(cancel_run, signal.SIGINT)


# ====================== Exit status of champollion-pipeline ======================


@pytest.mark.integration
def test_sigterm_exit_status_is_143(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-EA7CE415C546."""
    _check_documented_exit_status(cancel_run, signal.SIGTERM)


@pytest.mark.integration
def test_sigint_exit_status_is_130(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-1451602C76F5."""
    _check_documented_exit_status(cancel_run, signal.SIGINT)


# ====================== Stage rows of run_status.json after the signal ======================


@pytest.mark.integration
def test_sigterm_marks_running_stage_cancelled(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-92AE8856B397."""
    _check_stage_state(cancel_run, signal.SIGTERM, STAGE_A, "cancelled")


@pytest.mark.integration
def test_sigint_marks_running_stage_cancelled(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-53082DADDC4D."""
    _check_stage_state(cancel_run, signal.SIGINT, STAGE_A, "cancelled")


@pytest.mark.integration
def test_sigterm_marks_pending_stages_skipped(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-A09E017C79A7."""
    _check_stage_state(cancel_run, signal.SIGTERM, STAGE_B, "skipped")


@pytest.mark.integration
def test_sigint_marks_pending_stages_skipped(cancel_run):
    """REQ-RUNSTATUS-BDRABCZUK-A86F9B79FA1C."""
    _check_stage_state(cancel_run, signal.SIGINT, STAGE_B, "skipped")
