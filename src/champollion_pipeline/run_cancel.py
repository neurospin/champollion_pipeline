"""Cancel of a champollion-pipeline run, sequential or streaming, on SIGTERM or SIGINT (Linux only).

The batch GUI, or a remote ssh cancel, sends SIGTERM (or SIGINT) to the pid that run_status.json names. While the
sequential stage loop or the streaming run executes, run_cancellable catches that signal, sends SIGKILL (the first and
only signal) to every descendant process of champollion-pipeline, found by their parent process IDs in /proc, writes
the end of the cancelled run into run_status.json and returns the exit status 128 + the signal number. The SIGKILLs of
one round go out in one tight loop, every target resolved first, so a process pool's manager thread cannot send its
own SIGTERM to a pool worker in between. Importing this module installs nothing: the handlers exist only inside
run_cancellable, which restores the previous ones on its exit. A streaming run removes the outputs of its scans stopped
mid-run while RunCancelled unwinds through it (streaming/runner.py); this module never deletes a file.

Inputs:
    SIGTERM or SIGINT sent to champollion-pipeline while PipelineOrchestrator.run or the streaming run executes.
    /proc/<pid>/stat of each process: its parent process ID, its state and its start time.

Outputs:
    SIGKILL to each descendant process of champollion-pipeline, never to another process (each (pid, start time) is
    read again just before its signal, through a pidfd).
    run_status.json (RunStatusFile.finish_cancelled): the running stage cancelled, the pending stages skipped, the run's
    end time and exit status.
    One WARNING record naming the signal, the number of stage processes killed and the exit status; one more naming
    the process IDs that could not be killed or still ran after KILL_SETTLE_SECONDS.

```mermaid
flowchart LR
    signal([SIGTERM / SIGINT]) --> this[run_cancel.py]
    proc[(/proc)] -.read.-> this
    this -->|SIGKILL| tree[stage process tree]
    this -.finish_cancelled.-> status[(outputs_path/run_status.json)]
    cli[cli.py] -.run_cancellable.-> this
```
"""

import ctypes
import errno
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from champollion_pipeline.run_status import RunStatusFile

logger = logging.getLogger(__name__)

CANCEL_SIGNALS = (signal.SIGTERM, signal.SIGINT)
SIGNAL_EXIT_BASE = 128
KILL_SETTLE_SECONDS = 10.0
KILL_POLL_SECONDS = 0.05
KILL_SWITCH_INTERVAL_SECONDS = 1.0
PR_SET_CHILD_SUBREAPER = 36
PROC = Path("/proc")

_ENDED_STATES = frozenset("ZXx")


@dataclass(frozen=True)
class ProcessEntry:
    """One process of the /proc snapshot: its process ID, parent process ID, state letter and start time (ticks)."""

    pid: int
    ppid: int
    state: str
    starttime: int


@dataclass(frozen=True)
class KillReport:
    """What kill_descendants did: the process IDs sent SIGKILL, those whose SIGKILL was refused, and those still
    running at the deadline."""

    killed: tuple[int, ...]
    refused: tuple[int, ...]
    survivors: tuple[int, ...]


class RunCancelled(BaseException):
    """The run was cancelled by a signal; a BaseException, so PipelineStage.execute's `except Exception` never turns
    it into a failed stage."""

    def __init__(self, signum: int, report: KillReport) -> None:
        super().__init__(signum, report)
        self.signum = signum
        self.report = report

    @property
    def exit_status(self) -> int:
        """The exit status of the cancelled process: 128 + the signal number."""
        return compute_cancel_exit_status(self.signum)


def compute_cancel_exit_status(signum: int) -> int:
    """SIGNAL_EXIT_BASE + signum: 143 for SIGTERM, 130 for SIGINT."""
    assert signum in [2, 15], "RunCancel.compute_cancel_exit_status pre: signum in [2, 15]"
    result = SIGNAL_EXIT_BASE + signum
    assert result == 128 + signum, "RunCancel.compute_cancel_exit_status post: result == 128 + signum"
    return result


def parse_stat(pid: int, text: str) -> ProcessEntry:
    """The entry of the /proc/<pid>/stat text: state, parent process ID and start time (fields 3, 4 and 22 of proc(5)).

    The command name may hold spaces and parentheses, so the fields are read after its last closing parenthesis.
    """
    rest = text.rsplit(")", 1)[1].split()
    return ProcessEntry(pid=pid, ppid=int(rest[1]), state=rest[0], starttime=int(rest[19]))


def compute_descendants(entries: Mapping[int, ProcessEntry], root: int) -> list[ProcessEntry]:
    """Every descendant of root by parent process ID links, root excluded, breadth first, ascending process IDs per
    level, each process once. Process group and session never count."""
    children: dict[int, list[ProcessEntry]] = {}
    for entry in entries.values():
        children.setdefault(entry.ppid, []).append(entry)
    seen = {root}
    result: list[ProcessEntry] = []
    level = [root]
    while level:
        next_level: list[int] = []
        for parent in level:
            for entry in sorted(children.get(parent, ()), key=lambda item: item.pid):
                if entry.pid in seen:
                    continue
                seen.add(entry.pid)
                result.append(entry)
                next_level.append(entry.pid)
        level = sorted(next_level)
    return result


def _read_entry(pid: int) -> ProcessEntry | None:
    """The entry of the process pid, or None when it is gone or unreadable."""
    try:
        text = (PROC / str(pid) / "stat").read_text()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    except OSError as error:
        if error.errno == errno.ESRCH:
            return None
        raise
    return parse_stat(pid, text)


def read_process_table() -> dict[int, ProcessEntry]:
    """Every numeric /proc/<pid>/stat; a process gone or unreadable between listing and reading is left out."""
    table: dict[int, ProcessEntry] = {}
    for path in sorted(PROC.iterdir()):
        if not path.name.isdigit():
            continue
        entry = _read_entry(int(path.name))
        if entry is not None:
            table[entry.pid] = entry
    return table


def _set_child_subreaper() -> bool:
    """prctl(PR_SET_CHILD_SUBREAPER, 1) on this process: a descendant orphaned by a kill is re-parented to it, so the
    next scan still finds it. False when the call fails."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def _resolve_target(entry: ProcessEntry) -> tuple[int | None, str]:
    """A pidfd of entry's process and "ready" when its start time is still entry's, else (None, "gone"); the fd is
    None (os.kill is used) when the kernel has no pidfd."""
    try:
        fd: int | None = os.pidfd_open(entry.pid)
    except ProcessLookupError:
        return None, "gone"
    except (OSError, AttributeError):
        fd = None
    try:
        current = _read_entry(entry.pid)
    except BaseException:
        _close_fd(fd)
        raise
    if current is None or current.starttime != entry.starttime:
        _close_fd(fd)
        return None, "gone"
    return fd, "ready"


def _close_fd(fd: int | None) -> None:
    """Close fd when it is one."""
    if fd is not None:
        os.close(fd)


def _send_sigkill(entry: ProcessEntry, fd: int | None) -> str:
    """SIGKILL to entry's process through fd (os.kill when fd is None): "killed", "gone" or "refused". Never closes
    fd, never reads a file, never logs."""
    try:
        if fd is not None:
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        else:
            os.kill(entry.pid, signal.SIGKILL)
    except ProcessLookupError:
        return "gone"
    except PermissionError:
        return "refused"
    return "killed"


def _kill_round(targets: list[ProcessEntry], killed: list[int], refused: list[int]) -> None:
    """Resolve every target first, then send each ready one SIGKILL in one loop under a raised switch interval (no
    file read, close or log between two sends), then close the fds."""
    ready: list[tuple[ProcessEntry, int | None]] = []
    outcomes: list[str] = []
    try:
        for entry in targets:
            fd, state = _resolve_target(entry)
            if state == "ready":
                ready.append((entry, fd))
        previous = sys.getswitchinterval()
        sys.setswitchinterval(KILL_SWITCH_INTERVAL_SECONDS)
        try:
            for entry, fd in ready:
                outcomes.append(_send_sigkill(entry, fd))
        finally:
            sys.setswitchinterval(previous)
    finally:
        for _, fd in ready:
            _close_fd(fd)
    for (entry, _), outcome in zip(ready, outcomes, strict=False):
        if outcome == "killed":
            killed.append(entry.pid)
        elif outcome == "refused":
            refused.append(entry.pid)


def kill_descendants(root: int) -> KillReport:
    """SIGKILL, as the first and only signal, to each running descendant of root, each (pid, start time) once, until
    none runs or KILL_SETTLE_SECONDS passed. Zombies count as ended and are never reaped here."""
    _set_child_subreaper()
    signalled: set[tuple[int, int]] = set()
    killed: list[int] = []
    refused: list[int] = []
    deadline = time.monotonic() + KILL_SETTLE_SECONDS
    while True:
        live = [entry for entry in compute_descendants(read_process_table(), root) if entry.state not in _ENDED_STATES]
        live = [entry for entry in live if entry.pid not in refused]
        if not live:
            return KillReport(tuple(killed), tuple(refused), ())
        targets = [entry for entry in live if (entry.pid, entry.starttime) not in signalled]
        signalled.update((entry.pid, entry.starttime) for entry in targets)
        _kill_round(targets, killed, refused)
        if time.monotonic() > deadline:
            return KillReport(tuple(killed), tuple(refused), tuple(entry.pid for entry in live))
        time.sleep(KILL_POLL_SECONDS)


class _CancelScope:
    """The state of the run_cancellable call in progress: active, and the cancel received (signal and report)."""

    def __init__(self) -> None:
        self.active = False
        self.cancelled: RunCancelled | None = None


_scope = _CancelScope()


def raise_if_cancelled() -> None:
    """Inside run_cancellable after a cancel signal: raise RunCancelled again (same signal and report); else nothing."""
    if _scope.active and _scope.cancelled is not None:
        raise RunCancelled(_scope.cancelled.signum, _scope.cancelled.report)


def _on_signal(signum: int, _frame) -> None:
    """The installed handler: kill the stage process tree, then raise RunCancelled; a second signal is ignored.
    No logging and no run_status.json write here (the main thread may hold the RunStatusFile lock)."""
    if _scope.cancelled is not None:
        return
    report = kill_descendants(os.getpid())
    _scope.cancelled = RunCancelled(signum, report)
    raise RunCancelled(signum, report)


def run_cancellable(run: Callable[[], int], status: RunStatusFile | None) -> int:
    """run() with the cancel handlers installed for SIGTERM and SIGINT; a cancelled run returns 128 + the signal
    number after status.finish_cancelled. Outside the main thread: run() with no handler."""
    if threading.current_thread() is not threading.main_thread():
        return run()
    saved = {signum: signal.getsignal(signum) for signum in CANCEL_SIGNALS}
    _scope.active = True
    _scope.cancelled = None
    try:
        for signum in CANCEL_SIGNALS:
            signal.signal(signum, _on_signal)
        result = run()
        raise_if_cancelled()
        return result
    except RunCancelled as cancelled:
        return _end_cancelled(cancelled, status)
    finally:
        for signum, handler in saved.items():
            signal.signal(signum, signal.SIG_DFL if handler is None else handler)
        _scope.active = False
        _scope.cancelled = None


def _end_cancelled(cancelled: RunCancelled, status: RunStatusFile | None) -> int:
    """Write the end of the cancelled run, log it and return its exit status."""
    exit_status = cancelled.exit_status
    if status is not None:
        status.finish_cancelled(exit_status)
    report = cancelled.report
    logger.warning(
        f"Run cancelled by {signal.Signals(cancelled.signum).name}: {len(report.killed)} stage processes killed; "
        f"exit status {exit_status}"
    )
    if report.refused or report.survivors:
        logger.warning(
            f"Stage processes not ended: refused {list(report.refused)}, still running after "
            f"{KILL_SETTLE_SECONDS} s {list(report.survivors)}"
        )
    return exit_status
