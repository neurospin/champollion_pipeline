"""Cancel of a streaming-mode champollion-pipeline run by SIGTERM or SIGINT (TASK-GUI-BDRABCZUK-C71526AB462E).

The batch GUI, or a remote ssh cancel, sends SIGTERM (or SIGINT) to the pid that run_status.json names. User answers
2026-12-03: the cancel covers the whole streaming run, from the first write of run_status.json to its end (model
fetch, dataset config, producer workers and consumer, combine); 128 + the signal number wins over the exit statuses 1
and 3; run_status.json gains a run-level state key; the outputs of scans stopped mid-run are deleted before exit; the
combined files are written atomically. User decisions 2026-12-03 10:40: the cancel deletes only the crops of the
run's mask version and the completion marker of a scan stopped mid-run, never its whole scans/<prefix> folder (Q3);
a scan whose producer worker had ended with its tiles complete keeps them (Q2).

Each process test starts champollion-pipeline --mode streaming in a separate Python process, in its own process
group, with the model fetch, the dataset config, the combine, the producer worker and the consumer replaced in the
runner module's namespace by the stand-ins of streaming_fixtures and streaming_cancel_consumers (no BrainVISA,
cortical_tiles or champollion_V1 code; the embedding engine module is a stub in that process). One run step blocks
(``entered_<step>``) and the test sends the signal while it waits. The producer pool and the consumer are real spawn
pool processes of the real runner.

Every process a test starts carries a per-test marker in its environment; the cleanup kills only the processes
holding that marker, so no other process of the user is touched, and none is left behind, even when a test fails.

Requirements (id, test):
- REQ-RUNSTATUS-BDRABCZUK-96E5F185DC17 test_sigterm_exit_status_is_143
- REQ-RUNSTATUS-BDRABCZUK-8E0AB5073C21 test_sigint_exit_status_is_130
- REQ-RUNSTATUS-BDRABCZUK-74102CDE14E5 test_sigterm_ends_descendant_processes
- REQ-RUNSTATUS-BDRABCZUK-DC6CC637CD85 test_sigint_ends_descendant_processes
- REQ-RUNSTATUS-BDRABCZUK-9C1BE83EF68B test_sigterm_sends_sigkill_first_to_descendants
- REQ-RUNSTATUS-BDRABCZUK-D89BFD2E9B58 test_sigint_sends_sigkill_first_to_descendants
- REQ-RUNSTATUS-BDRABCZUK-49C0ADB5A7F6 test_sigterm_spares_non_descendant_process
- REQ-RUNSTATUS-BDRABCZUK-4C253C7C4503 test_sigint_spares_non_descendant_process
- REQ-RUNSTATUS-BDRABCZUK-AF2174C6FB62 test_sigterm_writes_exit_status
- REQ-RUNSTATUS-BDRABCZUK-D26914A5B7D2 test_sigint_writes_exit_status
- REQ-RUNSTATUS-BDRABCZUK-7152A0234DC9 test_sigterm_writes_run_end_time
- REQ-RUNSTATUS-BDRABCZUK-03D7A8E66E09 test_sigint_writes_run_end_time
- REQ-RUNSTATUS-BDRABCZUK-B8C5ECF9FDD9 (supersedes -437D5A9EAA8A) test_sigterm_deletes_run_crops_of_running_scan
- REQ-RUNSTATUS-BDRABCZUK-7D609BCC14D1 (supersedes -C78B0A3391D5) test_sigint_deletes_run_crops_of_running_scan
- REQ-RUNSTATUS-BDRABCZUK-FA1C309C46C9 test_sigterm_deletes_tiles_marker_of_running_scan
- REQ-RUNSTATUS-BDRABCZUK-C90CBA7128F1 test_sigint_deletes_tiles_marker_of_running_scan
- REQ-RUNSTATUS-BDRABCZUK-E21929891DB2 test_sigterm_keeps_other_mask_version_crops_of_running_scan
- REQ-RUNSTATUS-BDRABCZUK-BDB85F796290 test_sigint_keeps_other_mask_version_crops_of_running_scan
- REQ-RUNSTATUS-BDRABCZUK-CBD7FC0063F5 test_sigterm_keeps_tiles_of_complete_scan
- REQ-RUNSTATUS-BDRABCZUK-978DB4281D0E test_sigint_keeps_tiles_of_complete_scan
- REQ-RUNSTATUS-BDRABCZUK-A37D6D78E414 test_sigterm_deletes_rows_of_scan_being_embedded
- REQ-RUNSTATUS-BDRABCZUK-612238A5383B test_sigint_deletes_rows_of_scan_being_embedded
- REQ-RUNSTATUS-BDRABCZUK-1732ED190CAA test_combine_replaces_region_file_by_rename
- REQ-RUNSTATUS-BDRABCZUK-0C3588D05FB5 test_run_state_running_while_workers_run
- REQ-RUNSTATUS-BDRABCZUK-5C117656C93A test_sigterm_streaming_run_state_cancelled
- REQ-RUNSTATUS-BDRABCZUK-30B0CD6ADAC8 test_sigint_streaming_run_state_cancelled
"""

import contextlib
import csv
import json
import os
import signal
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from champollion_pipeline.config import DatasetConfig
from champollion_pipeline.derivatives_layout import compute_combined_embeddings_dir, compute_region_embeddings_dir
from champollion_pipeline.file_indexer import ScanId
from champollion_pipeline.streaming.combine import run_combine
from champollion_pipeline.streaming.settings import StreamingSettings
from champollion_pipeline.streaming.stages import compute_scan_tiles_dir
from champollion_pipeline.streaming.worker import TILES_COMPLETE_MARKER
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER
from tests.streaming_fixtures import PLAN_ENV, SIGNALS_ENV
from tests.test_main_cancel import CancelRun
from tests.test_main_cancel import _check_bystander_spared as check_bystander_spared
from tests.test_main_cancel import _check_exit_status as check_exit_status_written
from tests.test_main_cancel import _check_run_end_time as check_run_end_time

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc: Linux only")  # noqa: V107

REPO_ROOT = Path(__file__).resolve().parent.parent
STATUS_FILE = "run_status.json"
MARK_ENV = "STREAMING_CANCEL_MARK"
ROOT_ENV = "STREAMING_CANCEL_ROOT"
MASKS = "synthetic_masks"
# The mask version of an earlier run whose crops sit beside the run's own in a scan's folder.
EARLIER_MASKS = "earlier_synthetic_masks"
ACQUISITION = "default_acquisition"
# Model region name -> crop folder name (dots kept on disk, dropped in model names).
CROPS = {"SC-sylv_left": "S.C.-sylv.", "OCCIPITAL_right": "OCCIPITAL"}

# Seconds a test waits for the child to reach a step (the consumer process imports torch).
WAIT_SECONDS = 180
# Seconds a test waits for champollion-pipeline to exit after its signal (its kill settles within 10 s).
EXIT_WAIT_SECONDS = 60

# Run steps where the signal arrives (user answer 2026-12-03 Q2), and the plans that block there. A ``hold`` scan
# blocks in its producer worker; ``failed`` and ``qc_skip`` scans end first, so the run would exit 1 or 3 (Q3).
PHASES = {
    "model-fetch": {"hold": "fetch", "scans": {"sub-01": "ok"}, "await": ["fetch"]},
    "dataset-config": {"hold": "config", "scans": {"sub-01": "ok"}, "await": ["config"]},
    "workers": {"scans": {"sub-01": "ok", "sub-02": "hold"}, "await": ["worker_sub-02", "consumer"]},
    "workers-after-failed-scan": {
        "workers": 1,
        "scans": {"sub-01": "failed", "sub-02": "ok", "sub-03": "hold"},
        "await": ["worker_sub-03", "consumer"],
    },
    "workers-after-qc-skipped-scan": {
        "workers": 1,
        "scans": {"sub-01": "qc_skip", "sub-02": "ok", "sub-03": "hold"},
        "await": ["worker_sub-03", "consumer"],
    },
    "combine": {"hold": "combine", "scans": {"sub-01": "ok"}, "await": ["combine"]},
}

_DRIVER = r"""
import json
import os
import signal
import sys
import types

# A process started from a test runner may inherit SIGINT ignored; a user's shell starts it with the default handler.
signal.signal(signal.SIGINT, signal.default_int_handler)
# The embedding engine imports torch; no stand-in of this process embeds anything.
engine = types.ModuleType("champollion_pipeline.embedding_engine")
engine.EmbeddingEngine = None
sys.modules["champollion_pipeline.embedding_engine"] = engine

from champollion_pipeline import cli
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.streaming import runner
from tests import streaming_cancel_consumers, streaming_fixtures

PLAN = json.loads(os.environ[streaming_fixtures.PLAN_ENV])
ROOT = os.environ["STREAMING_CANCEL_ROOT"]

config = PipelineConfig(
    root_path=ROOT,
    data_path=os.path.join(ROOT, "data"),
    models_path=os.path.join(ROOT, "models"),
    outputs_path=os.path.join(ROOT, "outputs"),
)
config.mode = "streaming"
config.n_workers = PLAN.get("workers", 2)
config.log_to_file = False
dataset = config.dataset
dataset.morphologist_graphs = os.path.join(ROOT, "graphs")
dataset.cortical_tiles_output = os.path.join(ROOT, "tiles")
dataset.datasets_root = os.path.join(ROOT, "data", "DS")
dataset.masks_version = PLAN["masks"]
dataset.embeddings_only = True
dataset.hf_enabled = False
cli.create_default_config = lambda: config
cli.check_for_updates = lambda *args, **kwargs: None
runner.fetch_model_set = streaming_fixtures.held_fetch_model_set
runner.ensure_dataset_config = streaming_fixtures.held_dataset_config
runner.run_combine = streaming_fixtures.held_combine
runner.run_scan_worker = streaming_fixtures.scan_worker
runner.run_consumer = getattr(streaming_cancel_consumers, PLAN.get("consumer", "waiting_consumer"))
sys.exit(cli.main())
"""


def _stat_state(pid: int) -> str | None:
    """The state letter of the process pid, or None when it is gone."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return None


def _marked_pids(mark: str) -> list[int]:
    """The running (not zombie) processes whose environment holds MARK_ENV=mark."""
    needle = f"{MARK_ENV}={mark}".encode()
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            environ = (entry / "environ").read_bytes()
        except OSError:
            continue
        if needle in environ.split(b"\0") and _stat_state(int(entry.name)) not in (None, "Z", "X"):
            found.append(int(entry.name))
    return sorted(found)


class StreamingCancelRun(CancelRun):
    """One streaming champollion-pipeline child process with stand-ins, cancelled by a signal at one run step.

    The run's files live under tmp_path: outputs (run_status.json), graphs, tiles, data, models; the folders signals,
    work and the standard error file are CancelRun's. The bystander, the status reader and the end of the child are
    CancelRun's too; the marker, also put in the child's environment, lets the cleanup find every process of the run.
    """

    def __init__(self, tmp_path: Path) -> None:
        super().__init__(tmp_path)
        self.root = tmp_path
        self.plan: dict = {}

    @property
    def tiles(self) -> Path:
        return self.root / "tiles"

    @property
    def datasets_root(self) -> Path:
        return self.root / "data" / "DS"

    def start(self, phase: str = "workers", **extra) -> "StreamingCancelRun":
        """Start the child with the plan of phase (PHASES), updated with extra."""
        self.plan = {"masks": MASKS, "crops": CROPS, **PHASES[phase], **extra}
        for subject in self.plan["scans"]:
            (self.root / "graphs" / subject / "t1mri" / ACQUISITION).mkdir(parents=True)
        (self.root / "models").mkdir()
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN" and not k.startswith("CHAMPOLLION_")}
        paths = (str(REPO_ROOT / "src"), str(REPO_ROOT), env.get("PYTHONPATH"))
        env.update(
            {
                "PYTHONPATH": os.pathsep.join(p for p in paths if p),
                PLAN_ENV: json.dumps(self.plan),
                SIGNALS_ENV: str(self.signals),
                ROOT_ENV: str(self.root),
                MARK_ENV: self.mark,
            }
        )
        self.started = datetime.now().astimezone()
        self.stderr_file = self.stderr_path.open("w")
        self.process = subprocess.Popen(
            [sys.executable, "-c", _DRIVER, "--mode", "streaming", "--embeddings-only"],
            cwd=str(self.work),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=self.stderr_file,
            preexec_fn=lambda: os.setpgid(0, 0),
        )
        return self

    def wait_entered(self, _stage: str | None = None) -> None:
        """Wait until every step the plan awaits has dropped its entered_<step> file."""
        deadline = datetime.now() + timedelta(seconds=WAIT_SECONDS)
        for step in self.plan["await"]:
            marker = self.signals / f"entered_{step}"
            while not marker.exists():
                if self.process.poll() is not None:
                    pytest.fail(
                        f"champollion-pipeline exited {self.process.returncode} before {step}: {self.child_output()}"
                    )
                if datetime.now() > deadline:
                    pytest.fail(f"step {step} not reached within {WAIT_SECONDS} s: {self.child_output()}")
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.process.wait(timeout=0.05)

    def cancel(self, signum: int) -> int:
        """Send signum to champollion-pipeline once its run is blocked; return its exit status as a shell reports
        it (128 plus the signal number when it ended by a signal)."""
        self.wait_entered()
        os.kill(self.process.pid, signum)
        try:
            returncode = self.process.wait(timeout=EXIT_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            pytest.fail(
                f"champollion-pipeline did not exit within {EXIT_WAIT_SECONDS} s of signal {signum}: "
                f"{self.child_output()}"
            )
        return returncode if returncode >= 0 else 128 - returncode

    def survivors(self) -> list[int]:
        """The processes started by this run (marker in their environment) that still run."""
        return _marked_pids(self.mark)

    def stop(self) -> None:
        """End the child at once if it still runs (no stage to release)."""
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait()

    def cleanup(self) -> None:
        """CancelRun's cleanup, then SIGKILL to every process still holding the marker."""
        super().cleanup()
        for pid in self.survivors():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


@pytest.fixture
def streaming_run(tmp_path):
    run = StreamingCancelRun(tmp_path)
    yield run
    run.cleanup()


def _signal_test(check, signum: int, requirement: str, phases: list[str] | None = None):
    """A test of requirement: check(run, signum, phase) on a fresh StreamingCancelRun, at each of phases (the
    ``workers`` phase alone when phases is None)."""
    if phases is None:

        def test(streaming_run):
            check(streaming_run, signum, "workers")

    else:

        @pytest.mark.parametrize("phase", phases)
        def test(streaming_run, phase):
            check(streaming_run, signum, phase)

    test.__doc__ = f"{requirement}."
    return pytest.mark.integration(test)


def _region_csv(run: StreamingCancelRun, region: str) -> Path:
    return Path(compute_region_embeddings_dir(str(run.datasets_root), MASKS), region, "full_embeddings.csv")


def _write_rows(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dim1", "dim2", "ID"])
        writer.writerows([[0.1, 0.2, scan_id] for scan_id in ids])


def _ids_in(path: Path) -> list[str]:
    if not path.is_file():
        return []
    with open(path, newline="") as handle:
        return [row.get("ID") for row in csv.DictReader(handle)]


# ====================== Exit status of champollion-pipeline ======================


def _check_exit_status(run: StreamingCancelRun, signum: int, phase: str) -> None:
    run.start(phase)
    exit_status = run.cancel(signum)
    assert exit_status == 128 + signum, (
        f"champollion-pipeline exit status is {exit_status} after signal {signum} at {phase}, not {128 + signum}: "
        f"{run.child_output()}"
    )


test_sigterm_exit_status_is_143 = _signal_test(  # noqa: V107 - collected by pytest
    _check_exit_status, signal.SIGTERM, "REQ-RUNSTATUS-BDRABCZUK-96E5F185DC17", list(PHASES)
)
test_sigint_exit_status_is_130 = _signal_test(  # noqa: V107 - collected by pytest
    _check_exit_status, signal.SIGINT, "REQ-RUNSTATUS-BDRABCZUK-8E0AB5073C21", list(PHASES)
)


# ====================== Process tree ======================


def _check_tree_ended(run: StreamingCancelRun, signum: int, phase: str) -> None:
    run.start(phase, tree=True)
    run.cancel(signum)
    alive = run.survivors()
    assert not alive, (
        f"processes {alive} of the run still run after champollion-pipeline exited on signal {signum} at {phase}: "
        f"{run.child_output()}"
    )


def _check_sigkill_first(run: StreamingCancelRun, signum: int, phase: str) -> None:
    """The producer pool processes, the consumer and the held worker's tree all trap every other signal."""
    run.start(phase, tree=True, trap=True)
    run.cancel(signum)
    alive = run.survivors()
    caught = run.caught_signals()
    assert not alive and not caught, (
        f"after signal {signum}: processes {alive} still run; processes caught {caught} (caught_<pid>_<signal "
        f"number>) before their end, so SIGKILL was not the first signal: {run.child_output()}"
    )


TREE_PHASES = ["model-fetch", "workers"]
test_sigterm_ends_descendant_processes = _signal_test(  # noqa: V107 - collected by pytest
    _check_tree_ended, signal.SIGTERM, "REQ-RUNSTATUS-BDRABCZUK-74102CDE14E5", TREE_PHASES
)
test_sigint_ends_descendant_processes = _signal_test(  # noqa: V107 - collected by pytest
    _check_tree_ended, signal.SIGINT, "REQ-RUNSTATUS-BDRABCZUK-DC6CC637CD85", TREE_PHASES
)
test_sigterm_sends_sigkill_first_to_descendants = _signal_test(  # noqa: V107 - collected by pytest
    _check_sigkill_first, signal.SIGTERM, "REQ-RUNSTATUS-BDRABCZUK-9C1BE83EF68B"
)
test_sigint_sends_sigkill_first_to_descendants = _signal_test(  # noqa: V107 - collected by pytest
    _check_sigkill_first, signal.SIGINT, "REQ-RUNSTATUS-BDRABCZUK-D89BFD2E9B58"
)
# The checks of test_main_cancel, run on the workers phase: a sequential cancel and a streaming one share them.
test_sigterm_spares_non_descendant_process = _signal_test(  # noqa: V107 - collected by pytest
    lambda run, signum, _phase: check_bystander_spared(run, signum),
    signal.SIGTERM,
    "REQ-RUNSTATUS-BDRABCZUK-49C0ADB5A7F6",
)
test_sigint_spares_non_descendant_process = _signal_test(  # noqa: V107 - collected by pytest
    lambda run, signum, _phase: check_bystander_spared(run, signum),
    signal.SIGINT,
    "REQ-RUNSTATUS-BDRABCZUK-4C253C7C4503",
)


# ====================== run_status.json ======================

test_sigterm_writes_exit_status = _signal_test(  # noqa: V107 - collected by pytest
    lambda run, signum, _phase: check_exit_status_written(run, signum),
    signal.SIGTERM,
    "REQ-RUNSTATUS-BDRABCZUK-AF2174C6FB62",
)
test_sigint_writes_exit_status = _signal_test(  # noqa: V107 - collected by pytest
    lambda run, signum, _phase: check_exit_status_written(run, signum),
    signal.SIGINT,
    "REQ-RUNSTATUS-BDRABCZUK-D26914A5B7D2",
)
test_sigterm_writes_run_end_time = _signal_test(  # noqa: V107 - collected by pytest
    lambda run, signum, _phase: check_run_end_time(run, signum),
    signal.SIGTERM,
    "REQ-RUNSTATUS-BDRABCZUK-7152A0234DC9",
)
test_sigint_writes_run_end_time = _signal_test(  # noqa: V107 - collected by pytest
    lambda run, signum, _phase: check_run_end_time(run, signum),
    signal.SIGINT,
    "REQ-RUNSTATUS-BDRABCZUK-03D7A8E66E09",
)


@pytest.mark.integration
def test_run_state_running_while_workers_run(streaming_run):
    """REQ-RUNSTATUS-BDRABCZUK-0C3588D05FB5 (streaming mode)."""
    streaming_run.start("workers")
    streaming_run.wait_entered()
    state = streaming_run.status().get("state")
    assert state == "running", f"{STATUS_FILE} state is {state!r} while the producer workers run, not 'running'"


def _check_run_state_cancelled(run: StreamingCancelRun, signum: int, phase: str) -> None:
    run.start(phase)
    run.cancel(signum)
    state = run.status().get("state")
    assert state == "cancelled", f"{STATUS_FILE} state is {state!r} after signal {signum}, not 'cancelled'"


test_sigterm_streaming_run_state_cancelled = _signal_test(  # noqa: V107 - collected by pytest
    _check_run_state_cancelled, signal.SIGTERM, "REQ-RUNSTATUS-BDRABCZUK-5C117656C93A (streaming mode)"
)
test_sigint_streaming_run_state_cancelled = _signal_test(  # noqa: V107 - collected by pytest
    _check_run_state_cancelled, signal.SIGINT, "REQ-RUNSTATUS-BDRABCZUK-30B0CD6ADAC8 (streaming mode)"
)


# ====================== Outputs of scans stopped mid-run ======================


def _scan_tiles(run: StreamingCancelRun, subject: str) -> Path:
    """The scans/<scan path prefix> folder of the subject's scan under the run's cortical_tiles_output."""
    return Path(compute_scan_tiles_dir(str(run.tiles), ScanId(subject, ACQUISITION)))


def _crops(scan_tiles: Path, masks: str) -> Path:
    """The derivatives/crops/<masks> folder of a scan's tiles folder."""
    return scan_tiles / DERIVATIVES_FOLDER / "crops" / masks


def _files_under(folder: Path) -> dict[str, bytes]:
    """Each file below folder (relative path) with its content; empty when folder does not exist."""
    if not folder.is_dir():
        return {}
    return {str(path.relative_to(folder)): path.read_bytes() for path in sorted(folder.rglob("*")) if path.is_file()}


def _check_run_crops_deleted(run: StreamingCancelRun, signum: int, phase: str) -> None:
    """sub-02 is held in its producer worker with partial crops of the run's mask version."""
    run.start(phase)
    run.wait_entered()
    crops = _crops(_scan_tiles(run, "sub-02"), MASKS)
    assert crops.is_dir(), f"the held producer worker wrote no crops folder at {crops}"
    run.cancel(signum)
    assert not crops.exists(), (
        f"crops folder {crops} of the run's mask version, of the scan stopped mid-run, still exists after signal "
        f"{signum} (holds {sorted(_files_under(crops))}): {run.child_output()}"
    )


def _check_marker_deleted(run: StreamingCancelRun, signum: int, phase: str) -> None:
    """sub-02 is held in its producer worker after its completion marker was written, before the worker ended."""
    run.start(phase, marker=True)
    run.wait_entered()
    marker = _scan_tiles(run, "sub-02") / TILES_COMPLETE_MARKER
    assert marker.is_file(), f"the held producer worker wrote no completion marker at {marker}"
    run.cancel(signum)
    assert not marker.exists(), (
        f"completion marker {marker} of the scan stopped mid-run still exists after signal {signum}: "
        f"{run.child_output()}"
    )


def _check_other_masks_kept(run: StreamingCancelRun, signum: int, phase: str) -> None:
    """sub-02, held in its producer worker, already holds the crops of an earlier run on another mask version."""
    earlier = _crops(_scan_tiles(run, "sub-02"), EARLIER_MASKS)
    mask = earlier / "2mm" / CROPS["OCCIPITAL_right"] / "mask"
    mask.mkdir(parents=True)
    (mask / "Rskeleton.npy").write_bytes(b"crop of an earlier mask version")
    (mask / "Rskeleton_subject.csv").write_text("Subject\nsub-02\n")
    before = _files_under(earlier)
    run.start(phase)
    run.cancel(signum)
    after = _files_under(earlier)
    assert after == before, (
        f"after signal {signum}, the {EARLIER_MASKS} crops of the scan stopped mid-run changed: held "
        f"{sorted(before)}, now {sorted(after)}: {run.child_output()}"
    )


# Runs with a scan (sub-01) whose producer worker ended with its tiles complete when the signal comes: waiting for
# the consumer while one producer worker (the only one, so sub-01's has ended) holds sub-02; or being embedded by the
# real consumer, its engine held. Each maps to (PHASES entry, plan changes).
COMPLETE_SCAN_RUNS = {
    "waiting-for-consumer": ("workers", {"workers": 1}),
    "being-embedded": ("combine", {"hold": "", "consumer": "consumer_with_held_engine", "await": ["embed"]}),
}


def _check_complete_tiles_kept(run: StreamingCancelRun, signum: int, case: str) -> None:
    phase, changes = COMPLETE_SCAN_RUNS[case]
    run.start(phase, **changes)
    run.wait_entered()
    complete = _scan_tiles(run, "sub-01")
    marker = complete / TILES_COMPLETE_MARKER
    assert marker.is_file(), f"the producer worker of sub-01 wrote no completion marker at {marker}"
    before = _files_under(complete)
    run.cancel(signum)
    after = _files_under(complete)
    assert after == before, (
        f"after signal {signum} ({case}), the tiles of scan sub-01, complete before the signal, changed: held "
        f"{sorted(before)}, now {sorted(after)}: {run.child_output()}"
    )


def _check_rows_deleted(run: StreamingCancelRun, signum: int, _phase: str) -> None:
    """The scan being embedded already has its row in one region file (an earlier run stopped between two region
    writes) and none in the other; another scan has its rows in both. The real consumer runs, its engine held."""
    scan = str(ScanId("sub-01", ACQUISITION))
    first, second = sorted(CROPS)
    _write_rows(_region_csv(run, first), ["sub-00", scan])
    _write_rows(_region_csv(run, second), ["sub-00"])
    run.start("combine", hold="", consumer="consumer_with_held_engine", **{"await": ["embed"]})
    run.cancel(signum)
    holding = [region for region in sorted(CROPS) if scan in _ids_in(_region_csv(run, region))]
    assert not holding, (
        f"after signal {signum}, the region embeddings files of {holding} still hold a row of scan {scan}, "
        f"which was being embedded: {run.child_output()}"
    )


test_sigterm_deletes_run_crops_of_running_scan = _signal_test(  # noqa: V107 - collected by pytest
    _check_run_crops_deleted, signal.SIGTERM, "REQ-RUNSTATUS-BDRABCZUK-B8C5ECF9FDD9"
)
test_sigint_deletes_run_crops_of_running_scan = _signal_test(  # noqa: V107 - collected by pytest
    _check_run_crops_deleted, signal.SIGINT, "REQ-RUNSTATUS-BDRABCZUK-7D609BCC14D1"
)
test_sigterm_deletes_tiles_marker_of_running_scan = _signal_test(  # noqa: V107 - collected by pytest
    _check_marker_deleted, signal.SIGTERM, "REQ-RUNSTATUS-BDRABCZUK-FA1C309C46C9"
)
test_sigint_deletes_tiles_marker_of_running_scan = _signal_test(  # noqa: V107 - collected by pytest
    _check_marker_deleted, signal.SIGINT, "REQ-RUNSTATUS-BDRABCZUK-C90CBA7128F1"
)
test_sigterm_keeps_other_mask_version_crops_of_running_scan = _signal_test(  # noqa: V107 - collected by pytest
    _check_other_masks_kept, signal.SIGTERM, "REQ-RUNSTATUS-BDRABCZUK-E21929891DB2"
)
test_sigint_keeps_other_mask_version_crops_of_running_scan = _signal_test(  # noqa: V107 - collected by pytest
    _check_other_masks_kept, signal.SIGINT, "REQ-RUNSTATUS-BDRABCZUK-BDB85F796290"
)
test_sigterm_keeps_tiles_of_complete_scan = _signal_test(  # noqa: V107 - collected by pytest
    _check_complete_tiles_kept, signal.SIGTERM, "REQ-RUNSTATUS-BDRABCZUK-CBD7FC0063F5", list(COMPLETE_SCAN_RUNS)
)
test_sigint_keeps_tiles_of_complete_scan = _signal_test(  # noqa: V107 - collected by pytest
    _check_complete_tiles_kept, signal.SIGINT, "REQ-RUNSTATUS-BDRABCZUK-978DB4281D0E", list(COMPLETE_SCAN_RUNS)
)
test_sigterm_deletes_rows_of_scan_being_embedded = _signal_test(  # noqa: V107 - collected by pytest
    _check_rows_deleted, signal.SIGTERM, "REQ-RUNSTATUS-BDRABCZUK-A37D6D78E414"
)
test_sigint_deletes_rows_of_scan_being_embedded = _signal_test(  # noqa: V107 - collected by pytest
    _check_rows_deleted, signal.SIGINT, "REQ-RUNSTATUS-BDRABCZUK-612238A5383B"
)


# ====================== Combined files ======================

COMBINE_REGION = "OCCIPITAL"


@pytest.mark.unit
def test_combine_replaces_region_file_by_rename(tmp_path):
    """REQ-RUNSTATUS-BDRABCZUK-1732ED190CAA: a reader of the previous combined file keeps the previous complete
    content, as only a rename onto the path allows (a write in place changes the file under its reader)."""
    root = tmp_path / "DS"
    source = Path(compute_region_embeddings_dir(str(root), MASKS))
    for side in ("left", "right"):
        (source / f"{COMBINE_REGION}_{side}").mkdir(parents=True)
        (source / f"{COMBINE_REGION}_{side}" / "full_embeddings.csv").write_text("ID,dim1\nsub-01,0.5\nsub-02,0.7\n")
    combined = Path(compute_combined_embeddings_dir(str(root), MASKS))
    combined.mkdir(parents=True)
    previous_text = "ID,dim1\nsub-00,9.0\n"
    target = combined / f"{COMBINE_REGION}_left_embeddings.csv"
    target.write_text(previous_text)
    dataset = DatasetConfig(name="synthetic", datasets_root=str(root), masks_version=MASKS, regions=[COMBINE_REGION])
    settings = StreamingSettings(subjects_dir=str(tmp_path), output_dir=str(tmp_path / "out"), log_dir=str(tmp_path))
    with target.open(encoding="utf-8") as previous:
        run_combine(settings, dataset)
        kept = previous.read()
    assert "sub-01" in target.read_text(encoding="utf-8"), f"combine wrote no new content to {target}"
    assert kept == previous_text, f"the combined file open before the combine changed under its reader: {kept!r}"
