"""Stage 1 subject progress in <output>/derivatives/morphologist-6.0/progress.json (TASK-GUI-BDRABCZUK-1B4ABEEE0014).

User answers 2026-12-03: one unit is one input_qc.tsv row (total = all rows, skipped = rows with qc 0); a kept scan is
done when both L<subject>.arg and R<subject>.arg exist in its folds/3.1 folder and were modified after the run
started; failed stays 0 while morphologist-cli runs, then every kept scan without both graphs is failed; the file is
written once after the input QC, then the folders are searched every 5 s and the file rewritten only on change, then
once after morphologist-cli exits.

No Morphologist run here: the stage's execute_command is replaced by a fake morphologist-cli that writes graph files
under tmp_path and reads progress.json while it "runs". The search interval is a module constant the tests shorten,
so a test waits for at most a few seconds.
"""

import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

import champollion_pipeline.generate_morphologist_graphs as stage1_module
from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
from champollion_pipeline.stage_progress import PROGRESS_FILE, SubjectCounts, read_progress
from champollion_pipeline.utils.input_kind import stage1_subjects_dir
from tests.test_generate_morphologist_graphs import _write_nifti

pytestmark = pytest.mark.unit  # noqa: V107

DEFAULT_ACQUISITION = "default_acquisition"
SEARCH_SECONDS = 0.02  # the shortened search interval of these tests
WAIT_SECONDS = 3.0  # longest wait for one expected progress.json content
QUIET_SECONDS = 0.3  # about 15 searches with nothing new on disk
GRAPH_WRITE_DELAY = 0.05  # keeps a fake graph's mtime clear of the run start on coarse file system clocks


def _counts(total, done, failed, skipped):
    return SubjectCounts(total=total, done=done, failed=failed, skipped=skipped)


def _subjects_dir(output_dir: Path) -> Path:
    return Path(stage1_subjects_dir(str(output_dir)))


def _graph_folder(output_dir: Path, participant_id: str, acquisition: str = DEFAULT_ACQUISITION) -> Path:
    return _subjects_dir(output_dir) / participant_id / "t1mri" / acquisition / "default_analysis" / "folds" / "3.1"


def _write_graphs(output_dir: Path, participant_id: str, acquisition: str = DEFAULT_ACQUISITION, sides="LR"):
    """Write the hemisphere graph files of one scan; return their paths."""
    folder = _graph_folder(output_dir, participant_id, acquisition)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for side in sides:
        path = folder / f"{side}{participant_id}.arg"
        path.write_text("graph\n")
        paths.append(path)
    return paths


def _read_counts(output_dir: Path) -> SubjectCounts | None:
    return read_progress(_subjects_dir(output_dir))


def _wait_counts(output_dir: Path, expected: SubjectCounts) -> SubjectCounts | None:
    """Poll progress.json until it holds ``expected`` or WAIT_SECONDS pass; return the last counts read."""
    deadline = time.monotonic() + WAIT_SECONDS
    seen = _read_counts(output_dir)
    while seen != expected and time.monotonic() < deadline:
        time.sleep(0.01)
        seen = _read_counts(output_dir)
    return seen


@pytest.fixture
def dirs(tmp_path):
    """(input_dir, output_dir), both existing."""
    made = tuple(tmp_path / name for name in ("input", "output"))
    for folder in made:
        folder.mkdir()
    return made


@pytest.fixture  # noqa: V103 - requested via usefixtures
def fast_search(monkeypatch):
    """Shorten the stage 1 graph search interval so a test sees several searches in well under a second."""
    monkeypatch.setattr(stage1_module, "PROGRESS_SCAN_SECONDS", SEARCH_SECONDS)


@pytest.fixture
def three_rows(dirs):
    """Inputs giving three input_qc.tsv rows: sub-a and sub-b kept, sub-c excluded (duplicate_subject)."""
    input_dir, _ = dirs
    _write_nifti(input_dir / "sub-a.nii.gz")
    _write_nifti(input_dir / "sub-b.nii.gz")
    _write_nifti(input_dir / "sub-c.nii.gz")
    _write_nifti(input_dir / "sub-c.nii")
    return dirs


def _run(input_dir: Path, output_dir: Path, fake_cli, extra_args=()):
    """Run stage 1 with morphologist-cli replaced by ``fake_cli()`` (it returns the exit code); return run()."""
    script = GenerateMorphologistGraphs()
    script.parse_args([str(input_dir), str(output_dir), *extra_args])
    with patch.object(script, "execute_command", side_effect=lambda *args, **kwargs: fake_cli()):
        return script.run()


def _graph_writer(output_dir: Path, *scans, status=0):
    """A fake morphologist-cli writing the graphs of each (participant_id, acquisition, sides) scan, then exiting."""

    def fake_cli():
        time.sleep(GRAPH_WRITE_DELAY)
        for participant_id, acquisition, sides in scans:
            _write_graphs(output_dir, participant_id, acquisition, sides)
        return status

    return fake_cli


# ====================== Write after the input QC ======================


@pytest.mark.usefixtures("fast_search")
def test_progress_written_after_input_qc_before_morphologist_cli(three_rows):
    """REQ-RUNSTATUS-BDRABCZUK-828E813CC286: total = all rows, skipped = rows with qc 0, before morphologist-cli."""
    input_dir, output_dir = three_rows
    seen_at_start = []

    def fake_cli():
        seen_at_start.append(_read_counts(output_dir))
        return 0

    _run(input_dir, output_dir, fake_cli)

    assert seen_at_start == [_counts(3, 0, 0, 1)]


@pytest.mark.usefixtures("fast_search")
def test_progress_written_when_input_qc_keeps_no_scan(dirs):
    """REQ-RUNSTATUS-BDRABCZUK-828E813CC286: no kept scan, no morphologist-cli, one write with skipped = total."""
    input_dir, output_dir = dirs
    _write_nifti(input_dir / "sub-c.nii.gz")
    _write_nifti(input_dir / "sub-c.nii")
    calls = []

    result = _run(input_dir, output_dir, lambda: calls.append("morphologist-cli") or 0)

    assert result == 1
    assert calls == []
    assert _read_counts(output_dir) == _counts(1, 0, 0, 1)


# ====================== While morphologist-cli runs ======================


@pytest.mark.usefixtures("fast_search")
def test_done_counts_scans_with_both_graphs_while_running(three_rows):
    """REQ-RUNSTATUS-BDRABCZUK-4F7426408D9A: sub-a has both graphs, sub-b only its left one: done 1."""
    input_dir, output_dir = three_rows
    seen = []

    def fake_cli():
        time.sleep(GRAPH_WRITE_DELAY)
        _write_graphs(output_dir, "sub-a")
        _write_graphs(output_dir, "sub-b", sides="L")
        seen.append(_wait_counts(output_dir, _counts(3, 1, 0, 1)))
        return 0

    _run(input_dir, output_dir, fake_cli)

    assert seen == [_counts(3, 1, 0, 1)]


@pytest.mark.usefixtures("fast_search")
def test_failed_zero_while_morphologist_cli_runs(three_rows):
    """REQ-RUNSTATUS-BDRABCZUK-4E722D110E54: sub-b has no graph yet; failed stays 0 until morphologist-cli exits."""
    input_dir, output_dir = three_rows
    seen = []

    def fake_cli():
        time.sleep(GRAPH_WRITE_DELAY)
        _write_graphs(output_dir, "sub-a")
        counts = _wait_counts(output_dir, _counts(3, 1, 0, 1))
        time.sleep(QUIET_SECONDS)
        seen.append((counts, _read_counts(output_dir)))
        return 0

    _run(input_dir, output_dir, fake_cli)

    assert seen, "morphologist-cli was not started"
    during, later = seen[0]
    assert during is not None and during.failed == 0, f"progress while running: {during}"
    assert later is not None and later.failed == 0, f"progress while running: {later}"


def test_graph_search_interval_is_5_seconds():
    """REQ-RUNSTATUS-BDRABCZUK-EDC8B4371D54: the interval of the graph search (user answer 2026-12-03).

    The other tests shorten this constant and only see the counts change because the search waits for it.
    """
    assert stage1_module.PROGRESS_SCAN_SECONDS == 5


@pytest.mark.usefixtures("fast_search")
def test_progress_not_rewritten_while_counts_unchanged(three_rows):
    """REQ-RUNSTATUS-BDRABCZUK-7E577E76C88B: about 15 searches finding the counts of the last write leave the file."""
    input_dir, output_dir = three_rows
    progress = _subjects_dir(output_dir) / PROGRESS_FILE
    seen = []

    def fake_cli():
        before = _wait_counts(output_dir, _counts(3, 0, 0, 1))
        first = progress.stat() if progress.exists() else None
        time.sleep(QUIET_SECONDS)
        second = progress.stat() if progress.exists() else None
        seen.append((before, first, second))
        return 0

    _run(input_dir, output_dir, fake_cli)

    before, first, second = seen[0]
    assert before == _counts(3, 0, 0, 1)
    assert (second.st_ino, second.st_mtime_ns) == (first.st_ino, first.st_mtime_ns), "progress.json rewritten"


# ====================== Graph folder of a row ======================


@pytest.mark.usefixtures("fast_search")
def test_graphs_found_under_default_acquisition_without_bids(three_rows):
    """REQ-RUNSTATUS-BDRABCZUK-95BEA52C49B3: without --bids the graphs are under t1mri/default_acquisition."""
    input_dir, output_dir = three_rows

    scans = [("sub-a", DEFAULT_ACQUISITION, "LR"), ("sub-b", "other_acquisition", "LR")]

    _run(input_dir, output_dir, _graph_writer(output_dir, *scans))

    assert _read_counts(output_dir) == _counts(3, 1, 1, 1)


@pytest.mark.usefixtures("fast_search")
def test_graphs_found_under_row_acquisition_with_bids(dirs):
    """REQ-RUNSTATUS-BDRABCZUK-95BEA52C49B3: under --bids the graphs are under t1mri/<acquisition column>."""
    input_dir, output_dir = dirs
    _write_nifti(input_dir / "sub-a01_ses-1_T1w.nii.gz")
    _write_nifti(input_dir / "sub-b02_T1w.nii.gz")

    scans = [("sub-a01", "ses-1", "LR"), ("sub-b02", "ses-9", "LR")]  # sub-b02's acquisition is default_acquisition

    _run(input_dir, output_dir, _graph_writer(output_dir, *scans), extra_args=("--bids",))

    assert _read_counts(output_dir) == _counts(2, 1, 1, 0)


# ====================== Graphs of an earlier run ======================


@pytest.mark.usefixtures("fast_search")
def test_graphs_older_than_run_start_not_counted(three_rows):
    """REQ-RUNSTATUS-BDRABCZUK-981838AC18D4: sub-a's graphs predate the run, so sub-a is not done but failed.

    --overwrite hands sub-a to morphologist-cli although its graphs exist: without it sub-a is left out and counts
    as skipped (TASK-OVERWRITE-BDRABCZUK-483718D21D07, user decision 2026-12-08).
    """
    input_dir, output_dir = three_rows
    hour_ago = time.time() - 3600
    for path in _write_graphs(output_dir, "sub-a"):
        os.utime(path, (hour_ago, hour_ago))
    seen = []

    def fake_cli():
        time.sleep(QUIET_SECONDS)
        seen.append(_read_counts(output_dir))
        return 0

    _run(input_dir, output_dir, fake_cli, extra_args=("--overwrite",))

    assert seen == [_counts(3, 0, 0, 1)]
    assert _read_counts(output_dir) == _counts(3, 0, 2, 1)


# ====================== After morphologist-cli exits ======================


def test_done_counted_after_morphologist_cli_exits(three_rows, monkeypatch):
    """REQ-RUNSTATUS-BDRABCZUK-D0BB10C56C02: graphs written just before the exit, with no search in between, count."""
    monkeypatch.setattr(stage1_module, "PROGRESS_SCAN_SECONDS", 3600.0)
    input_dir, output_dir = three_rows

    scans = [("sub-a", DEFAULT_ACQUISITION, "LR"), ("sub-b", DEFAULT_ACQUISITION, "LR")]

    _run(input_dir, output_dir, _graph_writer(output_dir, *scans))

    assert _read_counts(output_dir) == _counts(3, 2, 0, 1)


@pytest.mark.usefixtures("fast_search")
def test_failed_counts_scans_missing_a_graph_after_exit(three_rows):
    """REQ-RUNSTATUS-BDRABCZUK-3A738FEFBB99: sub-b has only its left graph when morphologist-cli fails: failed 1."""
    input_dir, output_dir = three_rows

    scans = [("sub-a", DEFAULT_ACQUISITION, "LR"), ("sub-b", DEFAULT_ACQUISITION, "L")]

    result = _run(input_dir, output_dir, _graph_writer(output_dir, *scans, status=1))

    assert result == 1
    assert _read_counts(output_dir) == _counts(3, 1, 1, 1)
