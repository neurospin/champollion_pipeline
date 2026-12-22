"""Stability of the process-cancel tests (TASK-CANCELFLAKE-BDRABCZUK-A6BC3358A745, DEF-CANCELFLAKE-...-524E79BACD65).

tests/test_main_cancel.py and tests/test_streaming_cancel.py failed now and then in full-suite runs on a loaded machine
(RUN-INSTALL-BDRABCZUK-21B8AA55A08A, RUN-INSTALL-BDRABCZUK-4090DA75B931), each run on other tests of the family. Each
test here runs those files in a separate pytest process under a condition of the full suite, and passes only when that
pytest run passes:

- another process writing files under the working tree's data folder (the tests of other xdist workers write
  ``replay_<timestamp>.yaml`` files there while a cancel test runs).

Marked serial: the data folder writer must not disturb the tests of other xdist workers. Every process a test starts
here is ended by the test, even when it fails.

Requirements (id, test):
- REQ-CANCELFLAKE-BDRABCZUK-739C7A4837AA test_main_cancel_tests_pass_beside_data_folder_writer
"""

import contextlib
import os
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import pytest

pytestmark = [  # noqa: V107
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the process-cancel tests read /proc: Linux only"),
    pytest.mark.serial,
    pytest.mark.integration,
]

REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_CANCEL = "tests/test_main_cancel.py"

# Files per second the data folder writer creates.
WRITES_PER_SECOND = 10
# Seconds a pytest run of the cancel files may take before the test fails (a hang is a failure too).
RUN_TIMEOUT_SECONDS = 900
# Characters of the pytest run's output shown in a failure message.
OUTPUT_TAIL = 4000


def _pytest_env() -> dict[str, str]:
    """The environment of this process without the variables of the enclosing pytest, xdist or coverage run."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "COV_CORE_", "COVERAGE_"))}


def _run_pytest(files: list[str]) -> subprocess.CompletedProcess:
    """Run files in one pytest process (no xdist, no coverage) from the repository root; a run over
    RUN_TIMEOUT_SECONDS is killed and reported as failed."""
    command = [sys.executable, "-m", "pytest", *files, "-q", "-n", "0", "--no-cov", "-p", "no:cacheprovider", "-rfE"]
    process = subprocess.Popen(
        command,
        cwd=str(REPO_ROOT),
        env=_pytest_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        output, _ = process.communicate(timeout=RUN_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        output, _ = process.communicate()
        output += f"\n[killed after {RUN_TIMEOUT_SECONDS} s]"
    return subprocess.CompletedProcess(command, process.returncode, output)


def _failure(run: subprocess.CompletedProcess, condition: str) -> str:
    return f"pytest {' '.join(run.args[3:])} exited {run.returncode} {condition}:\n{run.stdout[-OUTPUT_TAIL:]}"


@contextlib.contextmanager
def _data_folder_writer(folder: Path, per_second: int):
    """A thread writing per_second new files into folder (created) until exit; folder is removed on exit, and the
    data folder above it too when this context created it and it is left empty."""
    data = folder.parent
    created_data = not data.exists()
    folder.mkdir(parents=True)
    stop = threading.Event()

    def write() -> None:
        count = 0
        while not stop.wait(1 / per_second):
            (folder / f"written_{count}.txt").write_text("written by the data folder writer\n")
            count += 1

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    try:
        yield folder
    finally:
        stop.set()
        writer.join()
        shutil.rmtree(folder, ignore_errors=True)
        if created_data:
            with contextlib.suppress(OSError):
                data.rmdir()


def test_main_cancel_tests_pass_beside_data_folder_writer():
    """REQ-CANCELFLAKE-BDRABCZUK-739C7A4837AA: test_main_cancel.py passes while another process writes WRITES_PER_SECOND
    files per second under the working tree's data folder."""
    folder = REPO_ROOT / "data" / f"cancel-stability-writer-{uuid.uuid4().hex}"
    with _data_folder_writer(folder, WRITES_PER_SECOND):
        run = _run_pytest([MAIN_CANCEL])
    assert run.returncode == 0, _failure(
        run, f"while {WRITES_PER_SECOND} files per second were written under {folder.parent}"
    )
