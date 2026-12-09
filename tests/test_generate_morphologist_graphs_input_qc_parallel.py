"""Stage 1 input QC over parallel processes: the --njobs option of generate_morphologist_graphs.py.

TASK-NTUI-BDRABCZUK-716A6391875C (perf, reference d39783b). Stage 1 checks its input NIfTI files with
check_nifti_inputs(paths, njobs); --njobs gives njobs. main.py forwards dataset.njobs to stage 1: that test
(REQ-NTUI-BDRABCZUK-2E28B5218487) lives in tests/test_pipeline_stages_split.py, on the Orchestration side.

REQ-NTUI-BDRABCZUK-8C9680E378C0: the --njobs value (None when absent) reaches check_nifti_inputs.
REQ-NTUI-BDRABCZUK-B6675785A77F: the same input_qc.tsv rows, in the same order, for --njobs 4 as for --njobs 1
(the written file, and the rows of compute_input_qc_rows that --plan prints).
REQ-NTUI-BDRABCZUK-276A921B80A2: an --njobs value below 1 is an argparse error of exit status 2 naming --njobs.
REQ-NTUI-BDRABCZUK-DDFD88F377D8: a broken process pool (a worker ended from outside) makes run() return 1 after an
error record naming BrokenProcessPool.
REQ-NTUI-BDRABCZUK-781631C6FA77: a broken process pool leaves no input_qc.tsv.

Synthetic NIfTI files only, built in tmp_path; morphologist-cli is never run.
"""

import concurrent.futures
import contextlib
import csv
import logging
import os
from concurrent.futures.process import BrokenProcessPool
from os.path import basename
from pathlib import Path
from unittest.mock import patch

import pytest

from champollion_pipeline import generate_morphologist_graphs as stage1_module
from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
from champollion_pipeline.utils import nifti_check
from tests.test_generate_morphologist_graphs import _write_nifti

STAGE_LOGGER = "champollion_pipeline.generate_morphologist_graphs"
BROKEN_POOL_MESSAGE = "A process in the process pool was terminated abruptly while the future was running or pending."

# (participant_id, qc, reason) in the order stage 1 writes them: sorted, whatever order the checks finish in.
EXPECTED_ROWS = [
    ("sub-01", "1", ""),
    ("sub-02", "0", "not_3d"),
    ("sub-03", "0", "invalid_geometry"),
    ("sub-04", "0", "truncated"),
    ("sub-05", "1", ""),
    ("sub-06", "0", "unreadable_header"),
    ("sub-07", "1", ""),
    ("sub-08", "0", "duplicate_subject"),
    ("sub-09", "0", "not_3d;invalid_geometry"),
]


@pytest.fixture
def qc_dirs(tmp_path):
    """Return (input_dir, output root of --njobs 1, output root of --njobs 4), the input holding one file per row."""
    input_dir = tmp_path / "input"
    (input_dir / "nested").mkdir(parents=True)
    _write_nifti(input_dir / "sub-05.nii.gz", dims=(128, 128, 64))
    _write_nifti(input_dir / "sub-01.nii")
    _write_nifti(input_dir / "sub-02.nii", dims=(4, 4, 4, 2))
    _write_nifti(input_dir / "sub-03.nii", zooms=(1.0, 0.0, 1.0))
    _write_nifti(input_dir / "sub-04.nii", missing_bytes=10)
    _write_nifti(input_dir / "sub-06.nii.gz", content=b"not a nifti file" * 40)
    _write_nifti(input_dir / "nested" / "sub-07.nii")
    _write_nifti(input_dir / "sub-08.nii")
    _write_nifti(input_dir / "sub-08.nii.gz")
    _write_nifti(input_dir / "sub-09.nii", dims=(4, 4, 4, 2), zooms=(1.0, 0.0, 1.0, 1.0))
    outputs = []
    for name in ("out_njobs_1", "out_njobs_4"):
        output = tmp_path / name
        output.mkdir()
        outputs.append(output)
    return input_dir, *outputs


def _script(input_dir, output_dir, *extra_args) -> GenerateMorphologistGraphs:
    script = GenerateMorphologistGraphs()
    script.parse_args([str(input_dir), str(output_dir), *extra_args])
    return script


def _written_rows(output_dir) -> list[tuple[str, str, str]]:
    """The (participant_id, qc, reason) rows of <output>/derivatives/morphologist-6.0/input_qc.tsv, in file order."""
    qc_path = Path(output_dir) / "derivatives" / "morphologist-6.0" / "input_qc.tsv"
    with qc_path.open(encoding="utf-8", newline="") as handle:
        return [(row["participant_id"], row["qc"], row["reason"]) for row in csv.DictReader(handle, delimiter="\t")]


def _row_tuples(rows) -> list[tuple[str, str, str]]:
    return [(row["participant_id"], str(row["qc"]), row["reason"]) for row in rows]


class _FakeCheck:
    """Stand-in for check_nifti_inputs: records each call's njobs and file names; sub-02 fails not_3d."""

    def __init__(self):
        self.njobs: list[int | None] = []
        self.names: list[str] = []

    def __call__(self, paths, njobs=None, by_trailer=False):
        self.njobs.append(njobs)
        names = [basename(str(path)) for path in paths]
        self.names += names
        return [("not_3d",) if name.startswith("sub-02") else () for name in names]


@pytest.mark.unit
def test_njobs_reaches_input_check(qc_dirs, monkeypatch):
    """REQ-NTUI-BDRABCZUK-8C9680E378C0: --njobs 3 reaches check_nifti_inputs as njobs=3."""
    input_dir, output_dir, _ = qc_dirs
    fake = _FakeCheck()
    monkeypatch.setattr(stage1_module, "check_nifti_inputs", fake)

    rows = _script(input_dir, output_dir, "--njobs", "3").compute_input_qc_rows()

    assert fake.njobs and set(fake.njobs) == {3}
    assert sorted(fake.names) == [
        "sub-01.nii",
        "sub-02.nii",
        "sub-03.nii",
        "sub-04.nii",
        "sub-05.nii.gz",
        "sub-06.nii.gz",
        "sub-07.nii",
        "sub-09.nii",
    ]
    reasons = {participant: reason for participant, _, reason in _row_tuples(rows)}
    assert reasons["sub-02"] == "not_3d" and reasons["sub-03"] == ""


@pytest.mark.unit
def test_absent_njobs_reaches_input_check_as_none(qc_dirs, monkeypatch):
    """REQ-NTUI-BDRABCZUK-8C9680E378C0: no --njobs reaches check_nifti_inputs as njobs=None."""
    input_dir, output_dir, _ = qc_dirs
    fake = _FakeCheck()
    monkeypatch.setattr(stage1_module, "check_nifti_inputs", fake)

    _script(input_dir, output_dir).compute_input_qc_rows()

    assert fake.njobs and set(fake.njobs) == {None}


@pytest.mark.unit
def test_input_qc_rows_equal_for_njobs_1_and_4(qc_dirs):
    """REQ-NTUI-BDRABCZUK-B6675785A77F: the written input_qc.tsv files hold the same rows in the same order."""
    input_dir, output_1, output_4 = qc_dirs
    for output_dir, njobs in ((output_1, "1"), (output_4, "4")):
        script = _script(input_dir, output_dir, "--njobs", njobs)
        with patch.object(script, "execute_command", return_value=0):
            script.run()

    assert _written_rows(output_1) == EXPECTED_ROWS
    assert _written_rows(output_4) == _written_rows(output_1)


@pytest.mark.unit
def test_plan_rows_equal_for_njobs_1_and_4(qc_dirs):
    """REQ-NTUI-BDRABCZUK-B6675785A77F: compute_input_qc_rows (read by --plan) gives the same rows in the same order."""
    input_dir, output_1, output_4 = qc_dirs

    rows_1 = _row_tuples(_script(input_dir, output_1, "--njobs", "1").compute_input_qc_rows())
    rows_4 = _row_tuples(_script(input_dir, output_4, "--njobs", "4").compute_input_qc_rows())

    assert rows_1 == EXPECTED_ROWS
    assert rows_4 == rows_1


class _BrokenExecutor:
    """Stand-in for ProcessPoolExecutor whose workers were killed from outside: each result raises BrokenProcessPool."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        self.shutdown()
        return False

    def map(self, fn, *iterables, **kwargs):
        def results():
            yield from ()  # a generator, as Executor.map: the error comes when the results are read
            raise BrokenProcessPool(BROKEN_POOL_MESSAGE)

        return results()

    def submit(self, fn, *args, **kwargs):
        future = concurrent.futures.Future()
        future.set_exception(BrokenProcessPool(BROKEN_POOL_MESSAGE))
        return future

    def shutdown(self, *args, **kwargs):
        return None


@pytest.fixture  # noqa: V103 - requested through usefixtures
def broken_pool(monkeypatch):
    """Four CPUs and a ProcessPoolExecutor, under either import form of nifti_check, whose workers die."""
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _BrokenExecutor)
    monkeypatch.setattr(nifti_check, "ProcessPoolExecutor", _BrokenExecutor, raising=False)


@pytest.mark.unit
@pytest.mark.parametrize("njobs", ["0", "-3"])
def test_njobs_below_1_refused_by_parser(qc_dirs, capsys, njobs):
    """REQ-NTUI-BDRABCZUK-276A921B80A2: --njobs 0 or -3 exits with status 2 and an error naming --njobs."""
    input_dir, output_dir, _ = qc_dirs

    with pytest.raises(SystemExit) as raised:
        _script(input_dir, output_dir, "--njobs", njobs)

    assert raised.value.code == 2
    assert "argument --njobs" in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.usefixtures("broken_pool")
def test_broken_pool_fails_stage1_naming_cause(qc_dirs, caplog):
    """REQ-NTUI-BDRABCZUK-DDFD88F377D8: run() returns 1 after an error record naming BrokenProcessPool."""
    input_dir, output_dir, _ = qc_dirs
    script = _script(input_dir, output_dir)

    with caplog.at_level(logging.WARNING, logger=STAGE_LOGGER), patch.object(script, "execute_command", return_value=0):
        exit_code = script.run()

    assert exit_code == 1
    errors = [r.getMessage() for r in caplog.records if r.name == STAGE_LOGGER and r.levelno >= logging.ERROR]
    assert any("BrokenProcessPool" in message for message in errors), errors


@pytest.mark.unit
@pytest.mark.usefixtures("broken_pool")
def test_broken_pool_writes_no_input_qc(qc_dirs):
    """REQ-NTUI-BDRABCZUK-781631C6FA77: after a broken pool, morphologist-6.0 holds no input_qc.tsv."""
    input_dir, output_dir, _ = qc_dirs
    script = _script(input_dir, output_dir)

    # Whether run() returns or raises is REQ-NTUI-BDRABCZUK-DDFD88F377D8's concern; here only the file counts.
    with patch.object(script, "execute_command", return_value=0), contextlib.suppress(BrokenProcessPool):
        script.run()

    assert not (Path(output_dir) / "derivatives" / "morphologist-6.0" / "input_qc.tsv").exists()
