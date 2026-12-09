"""The parallel input NIfTI check of stage 1 (src/champollion_pipeline/utils/nifti_check.py).

TASK-NTUI-BDRABCZUK-716A6391875C (perf, reference d39783b): check_nifti_inputs checks a list of files over
compute_input_check_workers(njobs, len(paths)) processes and returns, per path and in path order, what the serial
check_nifti_input returns (check_nifti_input is unchanged since the reference, so it is the reference here).

REQ-NTUI-BDRABCZUK-9FAD7C576F79: worker count = min(n_files, njobs), os.cpu_count() for a None njobs.
REQ-NTUI-BDRABCZUK-17F346583865: worker count when os.cpu_count() returns None.
REQ-NTUI-BDRABCZUK-A04BD6BCE5E3: results equal the serial check, in path order.
REQ-NTUI-BDRABCZUK-ACD5B9F468C8: a worker count N above 1 checks in a ProcessPoolExecutor of N workers.
REQ-NTUI-BDRABCZUK-2E04A382B582: a worker count of 1 checks in the calling process, without a pool.

Synthetic NIfTI files only, built in tmp_path. No timing assertion: the speed-up is measured on rosette by
TASK-SCALE-BDRABCZUK-8F970DD7371E, never on this workstation.
"""

import concurrent.futures
import gzip
import os
from typing import ClassVar

import pytest

from champollion_pipeline.utils import nifti_check
from champollion_pipeline.utils.nifti_check import (
    INVALID_GEOMETRY,
    NOT_3D,
    TRUNCATED,
    UNREADABLE_HEADER,
    check_nifti_input,
)
from tests.test_nifti_check import _nifti1, _nifti2

_BIG_SHAPE = (3, 256, 256, 128, 1, 1, 1, 1)
_BIG_VOXELS = 256 * 256 * 128


def _write_inputs(folder):
    """Write one file per check outcome under folder; return (paths, expected reasons), in input order.

    The first file is the largest gzip one, so a check that returns results in completion order instead of input
    order puts it out of place.
    """
    files = [
        ("big.nii.gz", gzip.compress(_nifti1(dim=_BIG_SHAPE, n_voxels=_BIG_VOXELS), 1), ()),
        ("plain.nii", _nifti1(), ()),
        ("big_endian.nii", _nifti1(order=">"), ()),
        ("nifti2.nii", _nifti2(), ()),
        ("four_d.nii", _nifti1(dim=(4, 4, 4, 4, 2, 1, 1, 1), n_voxels=128), (NOT_3D,)),
        ("zero_pixdim.nii", _nifti1(pixdim=(1.0, 0.0, 1.0, 1.0, 0, 0, 0, 0)), (INVALID_GEOMETRY,)),
        ("short.nii.gz", gzip.compress(_nifti1(n_voxels=10)), (TRUNCATED,)),
        (
            "two_failures.nii",
            _nifti1(dim=(4, 4, 4, 4, 2, 1, 1, 1), pixdim=(1.0, 0.0, 1.0, 1.0, 0, 0, 0, 0), n_voxels=128),
            (NOT_3D, INVALID_GEOMETRY),
        ),
        ("not_nifti.nii", b"not a nifti file" * 40, (UNREADABLE_HEADER,)),
    ]
    paths = []
    expected = []
    for name, data, reasons in files:
        path = folder / name
        path.write_bytes(data)
        paths.append(path)
        expected.append(reasons)
    paths += [folder / "missing.nii", folder]  # a path that cannot be opened, then a directory
    expected += [(UNREADABLE_HEADER,), (UNREADABLE_HEADER,)]
    return paths, expected


class _RecordingExecutor:
    """Stand-in for ProcessPoolExecutor: records max_workers and runs each call in the calling process."""

    created: ClassVar[list[int | None]] = []

    def __init__(self, max_workers=None, *args, **kwargs):
        type(self).created.append(max_workers)

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        self.shutdown()
        return False

    def map(self, fn, *iterables, **kwargs):
        return map(fn, *iterables)

    def submit(self, fn, *args, **kwargs):
        future = concurrent.futures.Future()
        future.set_result(fn(*args, **kwargs))
        return future

    def shutdown(self, *args, **kwargs):
        return None


class _ForbiddenExecutor:
    """Stand-in for ProcessPoolExecutor that fails the test when a pool is created."""

    def __init__(self, *args, **kwargs):
        raise AssertionError("a process pool was created for a worker count of 1")


def _replace_pool(monkeypatch, executor_class):
    """Put executor_class in place of ProcessPoolExecutor, under either import form of nifti_check."""
    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", executor_class)
    monkeypatch.setattr(nifti_check, "ProcessPoolExecutor", executor_class, raising=False)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("njobs", "n_files", "cpus", "expected"),
    [
        (8, 100, 4, 8),
        (22, 3, 4, 3),
        (1, 50, 6, 1),
        (4, 1, 6, 1),
        (None, 100, 6, 6),
        (None, 2, 6, 2),
    ],
)
def test_worker_count(monkeypatch, njobs, n_files, cpus, expected):
    """REQ-NTUI-BDRABCZUK-9FAD7C576F79."""
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    assert nifti_check.compute_input_check_workers(njobs, n_files) == expected


@pytest.mark.unit
@pytest.mark.parametrize(("n_files", "expected"), [(5, 1), (1, 1)])
def test_worker_count_without_cpu_count(monkeypatch, n_files, expected):
    """REQ-NTUI-BDRABCZUK-17F346583865."""
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert nifti_check.compute_input_check_workers(None, n_files) == expected


@pytest.mark.unit
@pytest.mark.parametrize("njobs", [1, 4])
def test_results_equal_serial_check_in_path_order(tmp_path, njobs):
    """REQ-NTUI-BDRABCZUK-A04BD6BCE5E3: also for unreadable files, which never abort the others."""
    paths, expected = _write_inputs(tmp_path)
    serial = [check_nifti_input(path) for path in paths]
    assert serial == expected, "the synthetic files do not give the reasons this test expects"

    results = nifti_check.check_nifti_inputs(paths, njobs)

    assert [tuple(reasons) for reasons in results] == serial


@pytest.mark.unit
def test_pool_has_worker_count_workers(tmp_path, monkeypatch):
    """REQ-NTUI-BDRABCZUK-ACD5B9F468C8: 3 workers for --njobs 3 over 11 files."""
    paths, expected = _write_inputs(tmp_path)
    _RecordingExecutor.created = []
    _replace_pool(monkeypatch, _RecordingExecutor)

    results = nifti_check.check_nifti_inputs(paths, 3)

    assert _RecordingExecutor.created == [3]
    assert [tuple(reasons) for reasons in results] == expected


@pytest.mark.unit
@pytest.mark.parametrize(("njobs", "n_files"), [(1, 11), (8, 1)], ids=["njobs_1", "one_file"])
def test_one_worker_checks_in_calling_process(tmp_path, monkeypatch, njobs, n_files):
    """REQ-NTUI-BDRABCZUK-2E04A382B582: --njobs 1, or a single file."""
    paths, expected = _write_inputs(tmp_path)
    _replace_pool(monkeypatch, _ForbiddenExecutor)

    results = nifti_check.check_nifti_inputs(paths[-n_files:], njobs)

    assert [tuple(reasons) for reasons in results] == expected[-n_files:]
