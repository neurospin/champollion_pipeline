"""Run status file of a champollion-pipeline run: <outputs_path>/run_status.json, schema_version 2.

The batch GUI, or any reader, follows a run's stage-level progress from this file after the GUI is closed. The file is
rewritten atomically at run open, at each stage start and end, at run finish (or the end of a run cancelled by SIGTERM
or SIGINT, run_cancel.py), and when the progress counts of a running stage change; there is no periodic heartbeat. No
write follows the run's end. While a stage runs, a ProgressPoll reads the progress.json file of its output folder
(stage_progress.py) every PROGRESS_POLL_SECONDS and merges the counts into the stage's row.

Inputs:
    The process: sys.argv (each secret option value written as ***), the host name and the process ID, captured
    when RunStatusFile is built.
    PipelineOrchestrator and ChampollionPipeline (cli.py): the outputs_path folder, the enabled stages in run order,
    each stage boundary and the exit status of the process.
    <stage output folder>/progress.json: the counts the running stage reports (stage_progress.py): subjects, or model
    folds for generate_embeddings and snapshot files for generate_snapshots (STAGE_UNITS).

Outputs:
    <outputs_path>/run_status.json: one JSON object (schema_version, argv, host, pid, started_at, ended_at,
    heartbeat_at, exit_status, state, stages [{name, state, started_at, ended_at, exit_code, <unit>?}]), <unit> being
    subjects (folds for generate_embeddings, snapshots for generate_snapshots, STAGE_UNITS) = {total, done, failed,
    skipped, updated_at} in the row of a stage that reported counts. The run-level state
    is running until the run ends, then completed (exit status 0), partial (3), failed (any other exit status) or
    cancelled (SIGTERM or SIGINT, run_cancel.py); sequential and streaming runs alike. Times are local ISO 8601
    date-times with their UTC offset, in milliseconds. When the file cannot be written, one warning names its path and
    the error and the run goes on. A malformed progress.json logs one warning per stage and keeps the last counts.

```mermaid
flowchart LR
    cli[cli.py] -.calls.-> this[run_status.py]
    progress[(stage output folder/progress.json)] -.ProgressPoll.-> this
    this --> status[(outputs_path/run_status.json)]
    status --> gui[batch GUI]
```
"""

import json
import logging
import os
import socket
import threading
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

from champollion_pipeline.stage_progress import PROGRESS_FILE as PROGRESS_FILE
from champollion_pipeline.stage_progress import MalformedProgress, SubjectCounts, read_progress, remove_progress
from champollion_pipeline.stage_progress import write_progress as write_progress

logger = logging.getLogger(__name__)

RUN_STATUS_FILE = "run_status.json"
SCHEMA_VERSION = 2
PENDING = "pending"
RUNNING = "running"
COMPLETED = "completed"
PARTIAL = "partial"
FAILED = "failed"
SKIPPED = "skipped"
CANCELLED = "cancelled"
SECRET_NAME_PARTS = ("token", "secret", "password", "key")
REDACTED = "***"
PROGRESS_POLL_SECONDS = 5.0
PROGRESS_STOP_TIMEOUT_SECONDS = 30.0
# The exit status of a partial run (some subjects skipped, no stage failed).
PARTIAL_EXIT_STATUS = 3
# Progress units: the key of a row's unit object.
SUBJECTS = "subjects"
FOLDS = "folds"
SNAPSHOTS = "snapshots"
# Named set: the stages whose progress unit is not SUBJECTS, with their unit. generate_embeddings runs one evaluate.py
# call per model fold (TASK-GUI-BDRABCZUK-3420834C67DB); generate_snapshots counts snapshot files, one per plot
# (TASK-GUI-BDRABCZUK-862560C4AE24).
STAGE_UNITS: dict[str, str] = {"generate_embeddings": FOLDS, "generate_snapshots": SNAPSHOTS}

_TERMINAL_STATES = frozenset((COMPLETED, PARTIAL, FAILED))


def _local_now() -> datetime:
    """The current local time with its UTC offset."""
    return datetime.now().astimezone()


def _iso(moment: datetime | None) -> str | None:
    """moment as an ISO 8601 date-time in milliseconds, with its UTC offset; None stays None."""
    return None if moment is None else moment.isoformat(timespec="milliseconds")


def stage_state(succeeded: bool, partial: bool) -> str:
    """The state of an ended stage: failed when it did not succeed, partial when it succeeded partly, else completed."""
    if not succeeded:
        result = FAILED
    elif partial:
        result = PARTIAL
    else:
        result = COMPLETED
    assert succeeded or result == "failed", 'RunStatusFile.stage_state post: succeeded or result == "failed"'
    assert not succeeded or not partial or result == "partial", (
        'RunStatusFile.stage_state post: not succeeded or not partial or result == "partial"'
    )
    assert not succeeded or partial or result == "completed", (
        'RunStatusFile.stage_state post: not succeeded or partial or result == "completed"'
    )
    return result


def run_state(exit_status: int) -> str:
    """The run-level state of a run that did not end on a cancel signal: completed for the exit status 0, partial for
    3, failed for any other value."""
    if exit_status == 0:
        return COMPLETED
    if exit_status == PARTIAL_EXIT_STATUS:
        return PARTIAL
    return FAILED


def progress_unit(stage: str) -> str:
    """The key of the unit object of the stage's row: its STAGE_UNITS unit, else SUBJECTS."""
    return STAGE_UNITS.get(stage, SUBJECTS)


def redact_argv(argv: Sequence[str]) -> list[str]:
    """A copy of argv with the value of each secret option replaced by ***; argv itself is left unchanged.

    argv[0] is the program and is copied as is. After it, an argument starting with - is an option, named by its text
    before the first = (the whole argument without =). The option is secret when its lower-case name contains a member
    of SECRET_NAME_PARTS. A secret option written name=value becomes name=***. A secret option without = takes the next
    argument as its value, replaced by ***, unless it is the last argument or the next argument starts with -: then
    nothing is replaced and that next argument is judged on its own.
    """
    result = list(argv)
    index = 1
    while index < len(result):
        argument = result[index]
        index += 1
        if not argument.startswith("-"):
            continue
        name, equals, _ = argument.partition("=")
        if not any(part in name.lower() for part in SECRET_NAME_PARTS):
            continue
        if equals:
            result[index - 1] = f"{name}={REDACTED}"
        elif index < len(result) and not result[index].startswith("-"):
            result[index] = REDACTED
            index += 1
    assert len(result) == len(argv), "RunStatusFile.redact_argv post: len(result) == len(argv)"
    return result


def _row_document(row: dict) -> dict:
    """A stage row as written: its times in ISO 8601, the unit object (progress_unit) only when the stage reported
    counts."""
    document = {**row, "started_at": _iso(row["started_at"]), "ended_at": _iso(row["ended_at"])}
    unit = progress_unit(row["name"])
    if unit in row:
        document[unit] = {**row[unit], "updated_at": _iso(row[unit]["updated_at"])}
    return document


class RunStatusFile:
    """The run_status.json document of one run and its atomic writes."""

    def __init__(self, argv: Sequence[str], *, clock: Callable[[], datetime] = _local_now) -> None:
        """Capture the process (argv, host, pid) and the run start time; nothing is written yet."""
        self._clock = clock
        self._argv = redact_argv(argv)
        self._host = socket.gethostname()
        self._pid = os.getpid()
        self._started_at = clock()
        self._ended_at: datetime | None = None
        self._exit_status: int | None = None
        # The run-level state: running from open until the end write, then run_state(exit_status) or cancelled.
        self._state: str | None = None
        self._rows: list[dict] = []
        self._path: Path | None = None
        # Set by finish or finish_cancelled: the final document is written, no method writes again.
        self._finished = False
        # Guards the rows and the shared temp file name: the orchestrator and one ProgressPoll thread write.
        self._lock = threading.Lock()

    @property
    def path(self) -> Path | None:
        """<absolute outputs_path>/run_status.json once opened, else None."""
        return self._path

    def open(self, outputs_path: str | os.PathLike, stage_names: Sequence[str]) -> None:
        """Create the outputs_path folder, one pending row per stage name in the given order, and write the file."""
        folder = Path(os.path.abspath(outputs_path))
        with self._lock:
            self._path = folder / RUN_STATUS_FILE
            self._rows = [
                {"name": name, "state": PENDING, "started_at": None, "ended_at": None, "exit_code": None}
                for name in stage_names
            ]
            self._state = RUNNING
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                logger.warning(f"Run status file {self._path} not written: {error}")
                return
            self._write()

    def stage_started(self, name: str) -> None:
        """Mark the stage running with its start time and write the file; a name with no row: ValueError. After the
        run's end: nothing."""
        with self._lock:
            if self._finished:
                return
            row = self._row(name)
            row["state"] = RUNNING
            row["started_at"] = self._clock()
            self._write()

    def stage_ended(self, name: str, state: str, exit_code: int | None) -> None:
        """Set the stage's end state (completed, partial or failed), end time and exit code and write the file."""
        if state not in _TERMINAL_STATES:
            raise ValueError(f"stage {name}: {state!r} is not an end state ({', '.join(sorted(_TERMINAL_STATES))})")
        with self._lock:
            if self._finished:
                return
            row = self._row(name)
            row["state"] = state
            row["ended_at"] = self._clock()
            row["exit_code"] = exit_code
            self._write()

    def stage_counts(self, name: str, *, total: int, done: int, failed: int, skipped: int) -> bool:
        """Set the unit object (progress_unit(name): subjects, folds for generate_embeddings, snapshots for
        generate_snapshots; counts and updated_at) of the stage's row and write the file; counts equal to the row's
        current ones, or the run already ended: nothing written, False. A name with no row: ValueError."""
        counts = {"total": total, "done": done, "failed": failed, "skipped": skipped}
        unit = progress_unit(name)
        with self._lock:
            if self._finished:
                return False
            row = self._row(name)
            current = row.get(unit)
            if current is not None and {key: current[key] for key in counts} == counts:
                return False
            row[unit] = {**counts, "updated_at": self._clock()}
            self._write()
        return True

    def stage_subjects(self, name: str, *, total: int, done: int, failed: int, skipped: int) -> bool:
        """stage_counts under its former name."""
        return self.stage_counts(name, total=total, done=done, failed=failed, skipped=skipped)

    def finish(self, exit_status: int) -> None:
        """Mark the pending stages skipped, set the run end time and exit status, and write the file; not opened, or
        the run already ended: nothing."""
        self._finish(exit_status, cancelled=False)

    def finish_cancelled(self, exit_status: int) -> None:
        """End of a run cancelled by a signal (RunCancel): the running stages cancelled with their end time (exit code
        kept), the pending stages skipped, the run end time and exit status; not opened, or the run already ended:
        nothing."""
        self._finish(exit_status, cancelled=True)

    def _finish(self, exit_status: int, *, cancelled: bool) -> None:
        """Write the final document once; with cancelled, running rows become cancelled first."""
        with self._lock:
            if self._path is None or self._finished:
                return
            self._finished = True
            self._ended_at = self._clock()
            for row in self._rows:
                if row["state"] == PENDING:
                    row["state"] = SKIPPED
                elif cancelled and row["state"] == RUNNING:
                    row["state"] = CANCELLED
                    row["ended_at"] = self._ended_at
            self._exit_status = exit_status
            self._state = CANCELLED if cancelled else run_state(exit_status)
            self._write()

    def _row(self, name: str) -> dict:
        """The row of the stage named name; ValueError when the file has none."""
        for row in self._rows:
            if row["name"] == name:
                return row
        raise ValueError(f"stage {name} has no row in {RUN_STATUS_FILE}")

    def _document(self, heartbeat_at: datetime) -> dict:
        """The schema_version 2 document, keys in schema order."""
        return {
            "schema_version": SCHEMA_VERSION,
            "argv": self._argv,
            "host": self._host,
            "pid": self._pid,
            "started_at": _iso(self._started_at),
            "ended_at": _iso(self._ended_at),
            "heartbeat_at": _iso(heartbeat_at),
            "exit_status": self._exit_status,
            "state": self._state,
            "stages": [_row_document(row) for row in self._rows],
        }

    def _write(self) -> None:
        """Called with the lock held. Write the document to a temp file in the same folder, then rename it onto the
        path; OSError: one warning."""
        if self._path is None:
            return
        text = json.dumps(self._document(self._clock()), indent=2) + "\n"
        tmp = self._path.with_name(f".{RUN_STATUS_FILE}.{self._pid}.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self._path)
        except OSError as error:
            logger.warning(f"Run status file {self._path} not written: {error}")
            tmp.unlink(missing_ok=True)


class ProgressPoll:
    """Context manager: follows <folder>/progress.json of one running stage into its run_status.json row.

    On enter, a stale progress.json is deleted and a daemon thread reads the file every interval seconds; on exit, the
    thread is stopped and joined, and the file is read once more, so the counts a stage wrote just before it ended
    reach the row before the caller writes its end state. A folder of None (or empty) means no poll at all.
    """

    def __init__(
        self,
        status: RunStatusFile,
        stage: str,
        folder: str | os.PathLike | None,
        *,
        interval: float = PROGRESS_POLL_SECONDS,
    ) -> None:
        """Nothing is read, deleted or started yet."""
        self._status = status
        self._stage = stage
        self._folder = Path(folder) if folder else None
        self._interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._malformed_logged = False
        self._error_logged = False

    def __enter__(self) -> "ProgressPoll":
        """Delete the stage's stale progress.json, then start the poll thread; no folder: nothing."""
        if self._folder is None:
            return self
        try:
            remove_progress(self._folder)
        except OSError as error:
            logger.warning(f"Stage progress file {self._folder / PROGRESS_FILE} not deleted: {error}")
        self._thread = threading.Thread(target=self._poll, name=f"progress-poll-{self._stage}", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> None:
        """Stop and join the poll thread, then read the file once more; never raises, so a stage error propagates."""
        if self._folder is None:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(PROGRESS_STOP_TIMEOUT_SECONDS)
            if self._thread.is_alive():
                logger.warning(
                    f"Progress poll of stage {self._stage} did not stop within {PROGRESS_STOP_TIMEOUT_SECONDS} s"
                )
        self._guarded_read()

    def read_once(self) -> None:
        """Merge the counts of the stage's progress.json into its row: missing file, nothing; malformed file, one
        warning the first time in this poll, nothing else; counts, written when they changed."""
        try:
            counts: SubjectCounts | None = read_progress(self._folder)
        except MalformedProgress as error:
            if not self._malformed_logged:
                self._malformed_logged = True
                logger.warning(
                    f"Stage progress file {self._folder / PROGRESS_FILE} is malformed ({error}); "
                    f"counts of stage {self._stage} kept"
                )
            return
        if counts is not None:
            self._status.stage_counts(self._stage, **counts.as_dict())

    def _poll(self) -> None:
        """The thread body: one read per interval until stopped."""
        while not self._stop.wait(self._interval):
            self._guarded_read()

    def _guarded_read(self) -> None:
        """read_once; any other exception logs one warning per poll and the poll goes on."""
        try:
            self.read_once()
        except Exception as error:
            if not self._error_logged:
                self._error_logged = True
                logger.warning(f"Progress poll of stage {self._stage} failed to read its counts: {error}")
