"""run_status.json follows the progress.json file of the running stage (TASK-GUI-BDRABCZUK-0AE8F2785444).

User answers 2026-12-01: each stage atomically rewrites a small progress.json in its output folder (Q1, channel A);
champollion-pipeline reads it while the stage runs, with a 5 s poll, and rewrites run_status.json only when a count
changed (Q2: no periodic heartbeat); schema_version stays 1 (Q3).

Like tests/test_run_status.py, each test starts champollion-pipeline in a separate Python process with --outputs-path
under tmp_path and reads the files that process writes. The child runs ``champollion_pipeline.cli.main()`` with the
orchestrator's stage registry replaced by test stages (no BrainVISA, cortical_tiles or champollion_V1 code): a test
stage has an output folder under tmp_path, drops an ``entered_<stage>`` file when it starts, can wait for a
``release_<stage>`` file, and can write its progress.json itself right before it ends. The test plays the stage's
progress writer by replacing progress.json atomically (a temporary file renamed onto it).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.staged_child_process import StagedChildProcess

REPO_ROOT = Path(__file__).resolve().parent.parent
STATUS_FILE = "run_status.json"
PROGRESS_FILE = "progress.json"

# Three stages the sequential mode runs in this order (registry order; their dependencies are not enabled).
STAGE_A = "run_cortical_tiles"
STAGE_B = "generate_champollion_config"
STAGE_C = "put_together_embeddings"
STAGES = (STAGE_A, STAGE_B, STAGE_C)
COUNT_KEYS = ("total", "done", "failed", "skipped")

# The poll interval of the user answer Q2, and the slack a loaded machine may add to one poll.
POLL_SECONDS = 5.0
POLL_SLACK = 2.5

_DRIVER = r"""
import json
import os
import sys
import time

from champollion_pipeline import cli
from champollion_pipeline._stage_base import StageResult

PLAN = json.loads(os.environ["PROGRESS_TEST_PLAN"])
SIGNALS = os.environ["PROGRESS_TEST_SIGNALS"]
OUTPUT_DIRS = json.loads(os.environ["PROGRESS_TEST_OUTPUT_DIRS"])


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
        return OUTPUT_DIRS.get(self.name)

    def execute(self):
        open(os.path.join(SIGNALS, "entered_" + self.name), "w").close()
        if self.plan.get("block"):
            release = os.path.join(SIGNALS, "release_" + self.name)
            deadline = time.monotonic() + 300
            while not os.path.exists(release) and time.monotonic() < deadline:
                time.sleep(0.02)
        counts = self.plan.get("write_at_end")
        if counts is not None:
            folder = OUTPUT_DIRS[self.name]
            tmp = os.path.join(folder, ".progress.json.test.tmp")
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(counts, handle)
            os.replace(tmp, os.path.join(folder, "progress.json"))
        return StageResult(self.name, True, "test stage", return_code=0, partial=False)


cli.PipelineOrchestrator.STAGE_REGISTRY = {name: TestStage for name in cli.PipelineOrchestrator.STAGE_REGISTRY}
cli.check_for_updates = lambda *args, **kwargs: None
sys.exit(cli.main())
"""


def _counts(total: int, done: int, failed: int, skipped: int) -> dict:
    return {"total": total, "done": done, "failed": failed, "skipped": skipped}


def _put_progress(folder: Path, text: str) -> None:
    """Replace folder/progress.json with text the way a stage does: a temporary file renamed onto it."""
    tmp = folder / ".progress.json.test.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, folder / PROGRESS_FILE)


class ProgressRun(StagedChildProcess):
    """One champollion-pipeline child process on test stages with output folders, and the files it writes."""

    def __init__(self, tmp_path: Path) -> None:
        self.outputs = tmp_path / "outputs"
        self.signals = tmp_path / "signals"
        self.work = tmp_path / "work"
        self.stage_dirs = {stage: tmp_path / "stage_outputs" / stage for stage in STAGES}
        for folder in (self.outputs, self.signals, self.work, *self.stage_dirs.values()):
            folder.mkdir(parents=True)
        self.console = tmp_path / "console.txt"
        self.process: subprocess.Popen | None = None
        self.stages = STAGES

    @property
    def status_path(self) -> Path:
        return self.outputs / STATUS_FILE

    def progress_path(self, stage: str) -> Path:
        return self.stage_dirs[stage] / PROGRESS_FILE

    def put_counts(self, stage: str, counts: dict) -> None:
        _put_progress(self.stage_dirs[stage], json.dumps(counts))

    def start(self, plan: dict) -> "ProgressRun":
        args = ["--stages", *STAGES, "--outputs-path", str(self.outputs)]
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN" and not k.startswith("CHAMPOLLION_")}
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT / "src"), env.get("PYTHONPATH")) if p)
        env["PROGRESS_TEST_PLAN"] = json.dumps(plan)
        env["PROGRESS_TEST_SIGNALS"] = str(self.signals)
        env["PROGRESS_TEST_OUTPUT_DIRS"] = json.dumps({stage: str(path) for stage, path in self.stage_dirs.items()})
        # The child keeps its own copy of the console file descriptor once started.
        with open(self.console, "w", encoding="utf-8") as console:
            self.process = subprocess.Popen(
                [sys.executable, "-c", _DRIVER, *args],
                cwd=str(self.work),
                env=env,
                stdout=console,
                stderr=subprocess.STDOUT,
                text=True,
            )
        return self

    def child_output(self) -> str:
        return self.output()

    def output(self) -> str:
        return self.console.read_text(encoding="utf-8", errors="replace")[-2000:] if self.console.exists() else ""

    def status(self) -> dict:
        assert self.status_path.is_file(), f"no {STATUS_FILE} in the outputs_path folder {self.outputs}"
        return json.loads(self.status_path.read_text(encoding="utf-8"))

    def row(self, stage: str) -> dict:
        rows = [row for row in self.status().get("stages", []) if row.get("name") == stage]
        assert len(rows) == 1, f"{STATUS_FILE} holds {len(rows)} rows named {stage}"
        return rows[0]

    def row_counts(self, stage: str) -> dict | None:
        """The total, done, failed and skipped of the stage row's subjects object; None without one."""
        subjects = self.row(stage).get("subjects")
        return None if subjects is None else {key: subjects.get(key) for key in COUNT_KEYS}

    def wait_counts(self, stage: str, counts: dict, within: float) -> float:
        """Wait until the stage row holds counts; the seconds it took, or a failed assertion after within seconds."""
        begin = time.monotonic()
        while time.monotonic() - begin <= within:
            if self.status_path.is_file() and self.row_counts(stage) == counts:
                return time.monotonic() - begin
            time.sleep(0.05)
        pytest.fail(f"{STATUS_FILE} row {stage} holds {self.row_counts(stage)}, not {counts}, after {within} s")


@pytest.fixture
def progress_run(tmp_path):
    run = ProgressRun(tmp_path)
    yield run
    run.stop()


@pytest.mark.integration
def test_progress_counts_reach_run_status_within_poll_interval(progress_run):
    """REQ-RUNSTATUS-BDRABCZUK-D22B44AB17C2."""
    progress_run.start({STAGE_A: {"block": True}})
    progress_run.wait_entered(STAGE_A)

    for counts in (_counts(10, 3, 1, 2), _counts(10, 6, 1, 2)):
        progress_run.put_counts(STAGE_A, counts)
        progress_run.wait_counts(STAGE_A, counts, within=POLL_SECONDS + POLL_SLACK)

    assert progress_run.row(STAGE_A)["state"] == "running"


@pytest.mark.integration
def test_run_status_not_rewritten_while_counts_unchanged(progress_run):
    """REQ-RUNSTATUS-BDRABCZUK-A344DF81EA1E."""
    first, second = _counts(8, 2, 0, 1), _counts(8, 5, 0, 1)
    progress_run.start({STAGE_A: {"block": True}})
    progress_run.wait_entered(STAGE_A)
    progress_run.put_counts(STAGE_A, first)
    progress_run.wait_counts(STAGE_A, first, within=POLL_SECONDS + POLL_SLACK)
    written = progress_run.status_path.read_bytes()
    written_at = progress_run.status_path.stat().st_mtime_ns

    progress_run.put_counts(STAGE_A, first)
    time.sleep(2 * POLL_SECONDS + 1)

    assert progress_run.status_path.stat().st_mtime_ns == written_at, f"{STATUS_FILE} rewritten with the same counts"
    assert progress_run.status_path.read_bytes() == written
    progress_run.put_counts(STAGE_A, second)
    progress_run.wait_counts(STAGE_A, second, within=POLL_SECONDS + POLL_SLACK)


@pytest.mark.integration
def test_counts_written_just_before_stage_end_kept(progress_run):
    """REQ-RUNSTATUS-BDRABCZUK-6944168596F3."""
    last = _counts(6, 5, 1, 0)
    progress_run.start({STAGE_A: {"write_at_end": last}})

    exit_status = progress_run.finish()

    assert exit_status == 0, progress_run.output()
    assert progress_run.row(STAGE_A)["state"] == "completed"
    assert progress_run.row_counts(STAGE_A) == last


@pytest.mark.integration
def test_stale_progress_file_deleted_at_stage_start(progress_run):
    """REQ-RUNSTATUS-BDRABCZUK-C17C1B79D01E."""
    progress_run.put_counts(STAGE_A, _counts(99, 99, 0, 0))
    progress_run.start({STAGE_A: {"block": True}})

    progress_run.wait_entered(STAGE_A)

    assert not progress_run.progress_path(STAGE_A).exists(), "progress.json of an earlier run still there"


@pytest.mark.integration
def test_missing_progress_file_leaves_subjects_unchanged(progress_run):
    """REQ-RUNSTATUS-BDRABCZUK-B5E72A5A8422."""
    counts = _counts(7, 4, 1, 0)
    progress_run.start({STAGE_A: {"block": True}})
    progress_run.wait_entered(STAGE_A)
    progress_run.put_counts(STAGE_A, counts)
    progress_run.wait_counts(STAGE_A, counts, within=POLL_SECONDS + POLL_SLACK)

    progress_run.progress_path(STAGE_A).unlink()
    time.sleep(POLL_SECONDS + POLL_SLACK)

    assert progress_run.row_counts(STAGE_A) == counts
    assert progress_run.row(STAGE_A)["state"] == "running"
    assert progress_run.finish() == 0, progress_run.output()
    assert progress_run.row_counts(STAGE_A) == counts


@pytest.mark.integration
def test_malformed_progress_file_leaves_subjects_unchanged(progress_run):
    """REQ-RUNSTATUS-BDRABCZUK-C5E10F9EEA0F."""
    counts = _counts(9, 4, 1, 1)
    malformed = (
        '{"total": 9, "done": 6, "failed"',
        '{"total": 9, "done": 6, "failed": 1}',
        '{"total": 9, "done": "6", "failed": 1, "skipped": 1}',
        '{"total": 9, "done": -6, "failed": 1, "skipped": 1}',
        "[9, 6, 1, 1]",
    )
    progress_run.start({STAGE_A: {"block": True}})
    progress_run.wait_entered(STAGE_A)
    progress_run.put_counts(STAGE_A, counts)
    progress_run.wait_counts(STAGE_A, counts, within=POLL_SECONDS + POLL_SLACK)

    for text in malformed:
        _put_progress(progress_run.stage_dirs[STAGE_A], text)
        time.sleep(POLL_SECONDS + POLL_SLACK)
        assert progress_run.row_counts(STAGE_A) == counts, f"subjects changed after progress.json {text!r}"

    assert progress_run.row(STAGE_A)["state"] == "running"
    assert progress_run.finish() == 0, progress_run.output()
    assert progress_run.row_counts(STAGE_A) == counts


@pytest.mark.integration
def test_malformed_progress_file_logged_once(progress_run):
    """REQ-RUNSTATUS-BDRABCZUK-923DEBE02B0F."""
    progress_run.start({STAGE_A: {"block": True}})
    progress_run.wait_entered(STAGE_A)
    _put_progress(progress_run.stage_dirs[STAGE_A], '{"total": 3, "done": "two"}')
    time.sleep(2 * POLL_SECONDS + POLL_SLACK)

    assert progress_run.finish() == 0, progress_run.output()

    console = progress_run.console.read_text(encoding="utf-8", errors="replace")
    path = str(progress_run.progress_path(STAGE_A))
    naming = [line for line in console.splitlines() if path in line]
    assert len(naming) == 1, f"expected one warning naming {path}, got {naming}"
