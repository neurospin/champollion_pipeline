"""The gzip ISIZE trailer check of stage 1 (src/champollion_pipeline/utils/nifti_check.py), --trailer-input-check.

TASK-NTUI-BDRABCZUK-D4B212B06AC1 (perf, reference d39783b): check_nifti_input_by_trailer judges a .nii.gz file by
its last four bytes (gzip ISIZE, little-endian) when they equal the expected size (vox_offset plus the product of
dim[1] to dim[dim[0]] times bitpix divided by 8, rounded up) below 2^32, without decompressing the voxel data; any
other file takes the full check, check_nifti_input, which is the reference here (unchanged since d39783b).

REQ-NTUI-BDRABCZUK-9FD39FB936D7: a trailer equal to the expected size gives no truncated reason (pins the one known
difference: a deflate stream damaged before an intact trailer passes, the full check flags it truncated).
REQ-NTUI-BDRABCZUK-43A2D81E90D3: the bytes read from such a file do not grow with its voxel count.
REQ-NTUI-BDRABCZUK-3556BA27573B: an expected size of 2^32 bytes or more takes the full check.
REQ-NTUI-BDRABCZUK-24315FA3393B: a trailer that differs from the expected size takes the full check.
REQ-NTUI-BDRABCZUK-31CD344D1301: a path that cannot be opened, or a file without the gzip magic, equals the full check.
REQ-NTUI-BDRABCZUK-46564BD85D9B: a single-member gzip file cut at a byte offset equals the full check.
REQ-NTUI-BDRABCZUK-FDA2D71069E7: check_nifti_inputs(..., by_trailer=True) returns the trailer check per path, in order.
REQ-NTUI-BDRABCZUK-1BC49A7F7364: check_nifti_inputs(..., by_trailer=True) checks in a pool of N workers for N above 1.

Synthetic NIfTI files only, built in tmp_path. No timing assertion: bytes read stand for the cost, measured from
/proc/self/io (Linux), so the test is independent of the machine's load.
"""

import gzip
import math
import random
import struct
from pathlib import Path

import pytest

from champollion_pipeline.utils import nifti_check
from champollion_pipeline.utils.nifti_check import (
    INVALID_GEOMETRY,
    NOT_3D,
    TRUNCATED,
    UNREADABLE_HEADER,
    check_nifti_input,
    check_nifti_input_by_trailer,
)
from tests.test_nifti_check import _nifti1, _nifti2
from tests.test_nifti_check_parallel import _RecordingExecutor, _replace_pool

_VOX_OFFSET = 352
_HEADER_MEMBER_BYTES = 400
_GZIP_TRAILER_BYTES = 8  # CRC32 then ISIZE, 4 bytes each, after the deflate stream
_DEFLATE_END_OF_BLOCK_MAX_BYTES = 2  # a Huffman end-of-block code is at most 15 bits


def _image(shape: tuple[int, int, int], seed: int = 0) -> bytes:
    """A 3-D uint8 NIfTI-1 image of random (incompressible) voxels."""
    n_voxels = math.prod(shape)
    return _nifti1(dim=(3, *shape, 1, 1, 1, 1), n_voxels=0) + random.Random(seed).randbytes(n_voxels)


def _expected_size(shape: tuple[int, ...]) -> int:
    return _VOX_OFFSET + math.prod(shape)


def _isize(data: bytes) -> int:
    """The little-endian unsigned integer of the last four bytes."""
    return struct.unpack("<I", data[-4:])[0]


def _damaged_middle(data: bytes) -> bytes:
    """data without 64 bytes taken from the middle of its deflate stream; the 8-byte gzip trailer stays intact."""
    middle = len(data) // 2
    return data[:middle] + data[middle + 64 :]


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


_SHAPE = (16, 16, 16)
_IMAGE = _image(_SHAPE)


def _accepted_cases() -> list[tuple[str, bytes, tuple[str, ...]]]:
    """(name, file bytes, reasons) of gzip files whose trailer equals the expected size."""
    four_d = _nifti1(dim=(4, 4, 4, 4, 2, 1, 1, 1), n_voxels=128)
    return [
        ("valid", gzip.compress(_IMAGE, 6), ()),
        (
            "last_member_alone_of_expected_size",
            gzip.compress(_IMAGE[:_HEADER_MEMBER_BYTES]) + gzip.compress(_IMAGE),
            (),
        ),
        ("damaged_middle_intact_trailer", _damaged_middle(gzip.compress(_IMAGE, 9)), ()),
        ("four_d", gzip.compress(four_d), (NOT_3D,)),
    ]


@pytest.mark.unit
@pytest.mark.parametrize(("name", "data", "reasons"), _accepted_cases(), ids=[case[0] for case in _accepted_cases()])
def test_trailer_equal_to_expected_size_is_not_truncated(tmp_path, name, data, reasons):
    """REQ-NTUI-BDRABCZUK-9FD39FB936D7: valid, a last member alone of the expected size, and the damaged middle."""
    path = _write(tmp_path / f"{name}.nii.gz", data)
    if name == "damaged_middle_intact_trailer":
        assert check_nifti_input(path) == (TRUNCATED,), "the full check should flag the damaged stream"

    result = check_nifti_input_by_trailer(path)

    assert TRUNCATED not in result
    assert result == reasons


def _bytes_read_by_process() -> int:
    """rchar of /proc/self/io: the bytes this process has read through read system calls."""
    for line in Path("/proc/self/io").read_text(encoding="ascii").splitlines():
        if line.startswith("rchar:"):
            return int(line.split()[1])
    raise AssertionError("/proc/self/io has no rchar line")


@pytest.mark.unit
def test_bytes_read_do_not_grow_with_voxel_count(tmp_path):
    """REQ-NTUI-BDRABCZUK-43A2D81E90D3: 1, 2 and 4 Mi random voxels; the full check would read each whole file."""
    shapes = [(64, 128, 128), (128, 128, 128), (128, 256, 128)]
    reads = []
    for index, shape in enumerate(shapes):
        path = _write(tmp_path / f"sub-{index}.nii.gz", gzip.compress(_image(shape, seed=index), 1))
        assert _isize(path.read_bytes()) == _expected_size(shape)
        before = _bytes_read_by_process()
        result = check_nifti_input_by_trailer(path)
        reads.append(_bytes_read_by_process() - before)
        assert result == ()

    assert max(reads) - min(reads) <= 64 * 1024, reads


@pytest.mark.unit
def test_expected_size_from_4_gib_takes_full_check(tmp_path):
    """REQ-NTUI-BDRABCZUK-3556BA27573B: dims forging 4 GiB of voxels, no voxel data; ISIZE equals expected mod 2^32."""
    dim = (3, 2048, 2048, 1024, 1, 1, 1, 1)
    data = gzip.compress(_nifti1(dim=dim, n_voxels=0))
    assert _expected_size(dim[1:4]) >= 2**32
    assert _isize(data) == _expected_size(dim[1:4]) % 2**32, "the trailer should match the expected size mod 2^32"
    path = _write(tmp_path / "forged.nii.gz", data)
    assert check_nifti_input(path) == (TRUNCATED,)

    assert check_nifti_input_by_trailer(path) == check_nifti_input(path)


def _two_members(cut_second: bool) -> bytes:
    """The header in member 1, the rest of the voxel bytes in member 2 (cut in its middle when cut_second)."""
    first = gzip.compress(_IMAGE[:_HEADER_MEMBER_BYTES])
    second = gzip.compress(_IMAGE[_HEADER_MEMBER_BYTES:])
    return first + (second[: len(second) // 2] if cut_second else second)


_MISMATCH_CASES = [
    ("short", gzip.compress(_nifti1(n_voxels=10)), _VOX_OFFSET + 64, (TRUNCATED,)),
    ("padded", gzip.compress(_nifti1(n_voxels=64) + b"\x00" * 100), _VOX_OFFSET + 64, ()),
    ("two_members_complete", _two_members(cut_second=False), _expected_size(_SHAPE), ()),
    ("two_members_second_cut", _two_members(cut_second=True), _expected_size(_SHAPE), (TRUNCATED,)),
]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "data", "expected_size", "reasons"), _MISMATCH_CASES, ids=[case[0] for case in _MISMATCH_CASES]
)
def test_trailer_mismatch_takes_full_check(tmp_path, name, data, expected_size, reasons):
    """REQ-NTUI-BDRABCZUK-24315FA3393B: short, padded and two-member files whose last ISIZE is not the expected size."""
    assert _isize(data) != expected_size
    path = _write(tmp_path / f"{name}.nii.gz", data)
    assert check_nifti_input(path) == reasons

    assert check_nifti_input_by_trailer(path) == check_nifti_input(path)


@pytest.mark.unit
def test_non_gzip_paths_equal_full_check(tmp_path):
    """REQ-NTUI-BDRABCZUK-31CD344D1301: uncompressed files of each outcome, a missing path and a directory."""
    paths = [
        _write(tmp_path / "plain.nii", _nifti1()),
        _write(tmp_path / "big_endian.nii", _nifti1(order=">")),
        _write(tmp_path / "nifti2.nii", _nifti2()),
        _write(tmp_path / "four_d.nii", _nifti1(dim=(4, 4, 4, 4, 2, 1, 1, 1), n_voxels=128)),
        _write(tmp_path / "zero_pixdim.nii", _nifti1(pixdim=(1.0, 0.0, 1.0, 1.0, 0, 0, 0, 0))),
        _write(tmp_path / "short.nii", _nifti1(n_voxels=10)),
        _write(tmp_path / "not_nifti.nii.gz", b"not a nifti file" * 40),
        tmp_path / "missing.nii.gz",
        tmp_path,
    ]
    full = [check_nifti_input(path) for path in paths]
    assert (
        full
        == [(), (), (), (NOT_3D,), (INVALID_GEOMETRY,), (TRUNCATED,), (UNREADABLE_HEADER,)] + [(UNREADABLE_HEADER,)] * 2
    )

    assert [check_nifti_input_by_trailer(path) for path in paths] == full


@pytest.mark.unit
def test_cut_file_equals_full_check_at_each_offset(tmp_path):
    """REQ-NTUI-BDRABCZUK-46564BD85D9B: cuts in the gzip header, the NIfTI header, the voxel data and the trailer.

    The full check reads the gzip stream to its end, so a cut that keeps every voxel byte (one inside the 8-byte
    CRC32/ISIZE trailer, or one that drops only the deflate end-of-block code, at most two bytes) is flagged truncated
    for its missing trailer; every earlier cut loses voxel bytes or header bytes and is flagged. The trailer check
    must equal the full check at every offset either way.
    """
    data = gzip.compress(_image((8, 8, 8), seed=7), 9)
    path = tmp_path / "cut.nii.gz"
    voxels_lost_before = len(data) - _GZIP_TRAILER_BYTES - _DEFLATE_END_OF_BLOCK_MAX_BYTES
    differences = []
    for offset in range(1, len(data)):
        path.write_bytes(data[:offset])
        full = check_nifti_input(path)
        if offset < voxels_lost_before:
            assert full in ((TRUNCATED,), (UNREADABLE_HEADER,)), (offset, full)
        else:
            assert full in ((), (TRUNCATED,)), (offset, full)
        by_trailer = check_nifti_input_by_trailer(path)
        if by_trailer != full:
            differences.append((offset, full, by_trailer))

    assert differences == []


def _corpus(folder: Path) -> tuple[list[Path], list[tuple[str, ...]]]:
    """(paths, trailer-check reasons) in input order; the largest gzip file first, so completion order shows."""
    files = [
        ("big.nii.gz", gzip.compress(_image((128, 128, 64), seed=3), 1), ()),
        ("valid.nii.gz", gzip.compress(_IMAGE), ()),
        ("damaged.nii.gz", _damaged_middle(gzip.compress(_IMAGE, 9)), ()),
        ("short.nii.gz", gzip.compress(_nifti1(n_voxels=10)), (TRUNCATED,)),
        ("two_members.nii.gz", _two_members(cut_second=False), ()),
        ("plain.nii", _nifti1(), ()),
        ("four_d.nii", _nifti1(dim=(4, 4, 4, 4, 2, 1, 1, 1), n_voxels=128), (NOT_3D,)),
        ("not_nifti.nii.gz", b"not a nifti file" * 40, (UNREADABLE_HEADER,)),
    ]
    paths = [_write(folder / name, data) for name, data, _ in files]
    reasons = [case[2] for case in files]
    return [*paths, folder / "missing.nii.gz"], [*reasons, (UNREADABLE_HEADER,)]


@pytest.mark.unit
@pytest.mark.parametrize("njobs", [1, 4])
def test_trailer_results_in_path_order(tmp_path, njobs):
    """REQ-NTUI-BDRABCZUK-FDA2D71069E7: in the calling process (--njobs 1) and over 4 spawned processes."""
    paths, expected = _corpus(tmp_path)

    results = nifti_check.check_nifti_inputs(paths, njobs, by_trailer=True)

    assert [tuple(reasons) for reasons in results] == expected
    assert [check_nifti_input_by_trailer(path) for path in paths] == expected


@pytest.mark.unit
def test_trailer_pool_has_worker_count_workers(tmp_path, monkeypatch):
    """REQ-NTUI-BDRABCZUK-1BC49A7F7364: 3 workers for --njobs 3 over 9 paths."""
    paths, expected = _corpus(tmp_path)
    _RecordingExecutor.created = []
    _replace_pool(monkeypatch, _RecordingExecutor)

    results = nifti_check.check_nifti_inputs(paths, 3, by_trailer=True)

    assert _RecordingExecutor.created == [3]
    assert [tuple(reasons) for reasons in results] == expected
