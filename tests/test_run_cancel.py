"""Unit tests of run_cancel.py, the cancel of a sequential champollion-pipeline run (TASK-GUI-BDRABCZUK-D517780B60E1).

The descendant walk and the exit status are checked on built values. Every check that sends a signal does it inside a
driver: a separate Python process the test starts, which starts its own process tree and calls run_cancel there, so a
kill_descendants call or a cancel signal only ever reaches processes the test started. The one in-process kill test
replaces the /proc snapshot by a table naming only the test's own child process.
"""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from champollion_pipeline import run_cancel
from champollion_pipeline.run_cancel import KillReport, ProcessEntry, RunCancelled

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc: Linux only")  # noqa: V107

REPO_ROOT = Path(__file__).resolve().parent.parent

# Seconds a driver may run before the test fails it; seconds a test's own sleeping process sleeps when nothing ends it.
DRIVER_TIMEOUT = 120
SLEEP_SECONDS = 600

# A process of the test's tree: catches every catchable signal but SIGCHLD (the kernel sends it when a child ends),
# drops caught_<pid>_<signal number> for each one caught, drops ready_<pid> once its handlers are in place, then
# sleeps. With a third argument "spawn", it first starts one more such process in a new session.
_TRAP = r"""
import os
import signal
import subprocess
import sys
import time

folder, seconds = sys.argv[1], int(sys.argv[2])


def caught(signum, frame):
    open(os.path.join(folder, f"caught_{os.getpid()}_{signum}"), "w").close()


for signum in signal.valid_signals():
    if signum not in (signal.SIGKILL, signal.SIGSTOP, signal.SIGCHLD):
        signal.signal(signum, caught)
if len(sys.argv) > 3:
    subprocess.Popen([sys.executable, "-c", os.environ["RUN_CANCEL_TEST_TRAP"], folder, str(seconds)],
                     start_new_session=True)
open(os.path.join(folder, f"ready_{os.getpid()}"), "w").close()
time.sleep(seconds)
"""

# kill_descendants on the driver's own tree: a trapping child that starts a trapping grandchild in a new session.
# Prints the KillReport, the child's return code and the grandchild's end signal (None when it was not re-parented
# to the driver), as JSON.
_KILL_DRIVER = r"""
import json
import os
import subprocess
import sys
import time

from champollion_pipeline import run_cancel

folder, seconds = sys.argv[1], sys.argv[2]
trap = os.environ["RUN_CANCEL_TEST_TRAP"]
child = subprocess.Popen([sys.executable, "-c", trap, folder, seconds, "spawn"])
deadline = time.monotonic() + 60
while len([n for n in os.listdir(folder) if n.startswith("ready_")]) < 2 and time.monotonic() < deadline:
    time.sleep(0.02)
ready = sorted(int(n.split("_")[1]) for n in os.listdir(folder) if n.startswith("ready_"))
grandchild = next(pid for pid in ready if pid != child.pid)
report = run_cancel.kill_descendants(os.getpid())
child_returncode = child.wait(timeout=60)
try:
    _, status = os.waitpid(grandchild, 0)
    grandchild_signal = os.WTERMSIG(status) if os.WIFSIGNALED(status) else None
except ChildProcessError:
    grandchild_signal = None
print(json.dumps({
    "child": child.pid,
    "grandchild": grandchild,
    "killed": list(report.killed),
    "refused": list(report.refused),
    "survivors": list(report.survivors),
    "child_returncode": child_returncode,
    "grandchild_signal": grandchild_signal,
}))
"""

# run_cancellable in the driver, with handlers of its own installed for SIGTERM and SIGINT: the run starts a sleeping
# child, then sends the signal named by argv[1] to the driver itself and waits. Prints the value run_cancellable
# returned, the child's return code and whether each handler afterwards is the driver's own again, as JSON.
_CANCEL_DRIVER = r"""
import json
import os
import signal
import subprocess
import sys
import time

from champollion_pipeline import run_cancel

signum = int(sys.argv[1])


def own_handler(received, frame):
    pass


for cancel_signal in (signal.SIGTERM, signal.SIGINT):
    signal.signal(cancel_signal, own_handler)
children = []


def run():
    children.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"]))
    os.kill(os.getpid(), signum)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        time.sleep(0.05)
    return 0


result = run_cancel.run_cancellable(run, None)
print(json.dumps({
    "result": result,
    "child_returncode": children[0].wait(timeout=60),
    "restored": [signal.getsignal(s) is own_handler for s in (signal.SIGTERM, signal.SIGINT)],
}))
"""


def _run_driver(script: str, *args: str) -> dict:
    """Run script in a new Python process with the repository's src on its path; its printed JSON."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT / "src"), env.get("PYTHONPATH")) if p)
    env["RUN_CANCEL_TEST_TRAP"] = _TRAP
    try:
        done = subprocess.run(
            [sys.executable, "-c", script, *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=DRIVER_TIMEOUT,
            start_new_session=True,
        )
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"driver did not end within {DRIVER_TIMEOUT} s: {error.stderr}")
    assert done.returncode == 0, f"driver exited {done.returncode}: {done.stderr[-2000:]}"
    return json.loads(done.stdout.strip().splitlines()[-1])


def _entry(pid: int, ppid: int) -> ProcessEntry:
    return ProcessEntry(pid=pid, ppid=ppid, state="S", starttime=1000 + pid)


@pytest.fixture
def own_sleeper():
    """A sleeping child process of the test, killed at the end only when it still runs."""
    process = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({SLEEP_SECONDS})"])
    yield process
    if process.poll() is None:
        process.kill()
    process.wait()


# ====================== The /proc descendant walk ======================


def test_parse_stat_reads_fields_after_command_name():
    """REQ-RUNSTATUS-BDRABCZUK-8D9880674255, REQ-RUNSTATUS-BDRABCZUK-4BCCB43893B0.

    A command name holding spaces and parentheses does not shift the state, parent process ID and start time."""
    rest = ["S", "17"] + ["0"] * 17 + ["987654"] + ["0"] * 10
    text = "4242 (odd ) name (x)) " + " ".join(rest)
    assert run_cancel.parse_stat(4242, text) == ProcessEntry(pid=4242, ppid=17, state="S", starttime=987654)


def test_compute_descendants_follows_parent_links_only():
    """REQ-RUNSTATUS-BDRABCZUK-8D9880674255, REQ-RUNSTATUS-BDRABCZUK-4BCCB43893B0,
    REQ-RUNSTATUS-BDRABCZUK-8421349BF110, REQ-RUNSTATUS-BDRABCZUK-CEF4D21A447D."""
    table = {
        entry.pid: entry
        for entry in (
            _entry(1, 0),
            _entry(10, 1),  # root
            _entry(11, 10),
            _entry(12, 10),
            _entry(13, 11),
            _entry(14, 13),
            _entry(20, 1),  # sibling of root
            _entry(21, 20),
            _entry(5, 10),  # lower process ID than its parent
        )
    }
    found = [entry.pid for entry in run_cancel.compute_descendants(table, 10)]
    assert sorted(found) == [5, 11, 12, 13, 14], f"descendants of 10: {found}"
    assert len(found) == len(set(found)), f"a descendant listed twice: {found}"


def test_compute_descendants_of_leaf_is_empty():
    """REQ-RUNSTATUS-BDRABCZUK-8421349BF110, REQ-RUNSTATUS-BDRABCZUK-CEF4D21A447D."""
    table = {1: _entry(1, 0), 10: _entry(10, 1), 11: _entry(11, 1)}
    assert run_cancel.compute_descendants(table, 10) == []


def test_process_table_walk_finds_own_child(own_sleeper):
    """REQ-RUNSTATUS-BDRABCZUK-8D9880674255, REQ-RUNSTATUS-BDRABCZUK-4BCCB43893B0,
    REQ-RUNSTATUS-BDRABCZUK-8421349BF110, REQ-RUNSTATUS-BDRABCZUK-CEF4D21A447D."""
    table = run_cancel.read_process_table()
    assert table[own_sleeper.pid].ppid == os.getpid(), f"/proc entry of the test's child: {table[own_sleeper.pid]}"
    found = {entry.pid for entry in run_cancel.compute_descendants(table, os.getpid())}
    assert own_sleeper.pid in found, f"the test's child {own_sleeper.pid} is not among the descendants {found}"
    assert os.getppid() not in found, f"the test runner's parent {os.getppid()} is listed as a descendant"


# ====================== The start time re-check ======================


def _snapshot_of(process: subprocess.Popen, starttime_shift: int) -> dict[int, ProcessEntry]:
    """A /proc snapshot naming only process, a child of the test, with its start time shifted by starttime_shift."""
    real = run_cancel.read_process_table()[process.pid]
    return {process.pid: ProcessEntry(process.pid, os.getpid(), real.state, real.starttime + starttime_shift)}


def _kill_from_snapshot(monkeypatch, snapshot: dict[int, ProcessEntry]) -> KillReport:
    """kill_descendants of the test process over snapshot only, with a 0.5 s deadline and the test process left as
    it is (no child subreaper)."""
    monkeypatch.setattr(run_cancel, "read_process_table", lambda: dict(snapshot))
    monkeypatch.setattr(run_cancel, "_set_child_subreaper", lambda: False)
    monkeypatch.setattr(run_cancel, "KILL_SETTLE_SECONDS", 0.5)
    return run_cancel.kill_descendants(os.getpid())


def test_kill_descendants_skips_reused_process_id(monkeypatch, own_sleeper):
    """REQ-RUNSTATUS-BDRABCZUK-8421349BF110, REQ-RUNSTATUS-BDRABCZUK-CEF4D21A447D.

    The snapshot names the process ID with an earlier start time: the process now at that ID is another one."""
    report = _kill_from_snapshot(monkeypatch, _snapshot_of(own_sleeper, -1))
    assert own_sleeper.poll() is None, f"the process at a reused process ID was signalled: {own_sleeper.returncode}"
    assert report.killed == (), f"killed {report.killed}, a process whose start time differs from the snapshot's"


def test_kill_descendants_kills_matching_start_time(monkeypatch, own_sleeper):
    """REQ-RUNSTATUS-BDRABCZUK-8D9880674255, REQ-RUNSTATUS-BDRABCZUK-4BCCB43893B0."""
    report = _kill_from_snapshot(monkeypatch, _snapshot_of(own_sleeper, 0))
    assert own_sleeper.wait(timeout=30) == -signal.SIGKILL, f"the test's child ended with {own_sleeper.returncode}"
    assert report.killed == (own_sleeper.pid,), f"kill report: {report}"


# ====================== SIGKILL, the only signal ======================


def test_kill_descendants_sends_sigkill_only(tmp_path):
    """REQ-RUNSTATUS-BDRABCZUK-E5FFA24EB132, REQ-RUNSTATUS-BDRABCZUK-8FAE4FADDDDB,
    REQ-RUNSTATUS-BDRABCZUK-8D9880674255, REQ-RUNSTATUS-BDRABCZUK-4BCCB43893B0."""
    outcome = _run_driver(_KILL_DRIVER, str(tmp_path), str(SLEEP_SECONDS))
    caught = sorted(path.name for path in tmp_path.glob("caught_*"))
    assert caught == [], f"the driver's tree caught signals other than SIGKILL: {caught}"
    assert outcome["child_returncode"] == -signal.SIGKILL, f"the driver's child: {outcome}"
    assert outcome["grandchild_signal"] in (signal.SIGKILL, None), f"the driver's grandchild: {outcome}"
    assert sorted(outcome["killed"]) == sorted([outcome["child"], outcome["grandchild"]]), f"kill report: {outcome}"
    assert outcome["survivors"] == [] and outcome["refused"] == [], f"kill report: {outcome}"


# ====================== Handlers around run_cancellable ======================


def test_run_cancellable_restores_handlers_after_run():
    """REQ-RUNSTATUS-BDRABCZUK-8421349BF110, REQ-RUNSTATUS-BDRABCZUK-CEF4D21A447D.

    Outside run_cancellable no cancel handler stays installed, so a later signal never walks the process tree."""
    before = {signum: signal.getsignal(signum) for signum in run_cancel.CANCEL_SIGNALS}
    during = {}

    def run() -> int:
        during.update({signum: signal.getsignal(signum) for signum in run_cancel.CANCEL_SIGNALS})
        return 7

    assert run_cancel.run_cancellable(run, None) == 7
    assert all(during[signum] is not before[signum] for signum in before), f"no handler installed during run: {during}"
    after = {signum: signal.getsignal(signum) for signum in run_cancel.CANCEL_SIGNALS}
    assert after == before, f"handlers before {before}, after {after}"


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"])
def test_run_cancellable_restores_handlers_after_cancel(signum):
    """REQ-RUNSTATUS-BDRABCZUK-EA7CE415C546, REQ-RUNSTATUS-BDRABCZUK-1451602C76F5,
    REQ-RUNSTATUS-BDRABCZUK-8D9880674255, REQ-RUNSTATUS-BDRABCZUK-4BCCB43893B0."""
    outcome = _run_driver(_CANCEL_DRIVER, str(int(signum)))
    assert outcome["restored"] == [True, True], f"the driver's own handlers not restored: {outcome}"
    assert outcome["result"] == 128 + signum, f"run_cancellable after signal {int(signum)}: {outcome}"
    assert outcome["child_returncode"] == -signal.SIGKILL, f"the run's child: {outcome}"


# ====================== RunCancelled and the exit status ======================


@pytest.mark.parametrize(
    ("signum", "expected"), [(signal.SIGTERM, 143), (signal.SIGINT, 130)], ids=["SIGTERM", "SIGINT"]
)
def test_compute_cancel_exit_status(signum, expected):
    """REQ-RUNSTATUS-BDRABCZUK-EA7CE415C546, REQ-RUNSTATUS-BDRABCZUK-1451602C76F5."""
    assert run_cancel.compute_cancel_exit_status(signum) == expected
    assert RunCancelled(signum, KillReport((), (), ())).exit_status == expected


class _StatusRecorder:
    """Stands for RunStatusFile: records the exit status finish_cancelled receives."""

    def __init__(self) -> None:
        self.cancelled_with: list[int] = []

    def finish_cancelled(self, exit_status: int) -> None:
        self.cancelled_with.append(exit_status)


@pytest.mark.parametrize(
    ("signum", "expected"), [(signal.SIGTERM, 143), (signal.SIGINT, 130)], ids=["SIGTERM", "SIGINT"]
)
def test_run_cancellable_maps_run_cancelled_to_exit_status(signum, expected):
    """REQ-RUNSTATUS-BDRABCZUK-EA7CE415C546, REQ-RUNSTATUS-BDRABCZUK-1451602C76F5."""
    status = _StatusRecorder()

    def run() -> int:
        raise RunCancelled(signum, KillReport((), (), ()))

    assert run_cancel.run_cancellable(run, status) == expected
    assert status.cancelled_with == [expected], f"finish_cancelled calls: {status.cancelled_with}"
