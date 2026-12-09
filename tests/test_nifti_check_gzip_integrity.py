"""Gzip integrity in the full stage 1 input check (src/champollion_pipeline/utils/nifti_check.py).

TASK-NTUI-BDRABCZUK-A6DB2D302936: check_nifti_input stopped reading at the expected decompressed size, so the gzip
module never read the 8-byte trailer (CRC32 then ISIZE) of the last member. A file that lost up to 10 trailing bytes,
or corrupt data of the right length, passed. The full check now gives the reason truncated to a member whose CRC32 or
ISIZE field does not match its decompressed data, to a last member whose trailer is incomplete, and to non-gzip bytes
after the last member (user answers 2026-12-09). Zero bytes after the last member stay accepted, as gzip and gunzip do.

--trailer-input-check (check_nifti_input_by_trailer) keeps its documented blind spot: not tested here.

Synthetic NIfTI files only, built in tmp_path.
"""

import gzip
import random

import pytest

from champollion_pipeline.utils.nifti_check import TRUNCATED, check_nifti_input
from tests.test_generate_morphologist_graphs import _qc_by_id, _run_stage, _write_nifti
from tests.test_nifti_check import _nifti1

_SHAPE = (16, 16, 16)
_N_VOXELS = 16 * 16 * 16
_SPLIT = 2000  # a byte offset inside the voxel data, where a two-member file starts its second member
_CRC32_OFFSET = -8  # the gzip trailer: CRC32 (4 bytes, little-endian) then ISIZE (4 bytes), at the end of a member
_ISIZE_OFFSET = -4
_TRAILER_BYTES = 8
_DEFLATE_TAIL_BYTES = 2  # a Huffman end-of-block code is at most 15 bits


def _image() -> bytes:
    """A 3-D uint8 NIfTI-1 image of random (incompressible) voxels; its expected size is its length."""
    return _nifti1(dim=(3, *_SHAPE, 1, 1, 1, 1), n_voxels=0) + random.Random(0).randbytes(_N_VOXELS)


_IMAGE = _image()


def _member(data: bytes, compresslevel: int = 9) -> bytes:
    """One gzip member of ``data``, with a fixed mtime so the bytes are reproducible."""
    return gzip.compress(data, compresslevel=compresslevel, mtime=0)


def _flip(data: bytes, offset: int) -> bytes:
    """``data`` with every bit of the byte at ``offset`` inverted."""
    flipped = bytearray(data)
    flipped[offset] ^= 0xFF
    return bytes(flipped)


def _write(path, data: bytes):
    path.write_bytes(data)
    return path


def test_crc32_field_mismatch_is_flagged(tmp_path):
    """REQ-NTUI-BDRABCZUK-B8EA0B45F6DE.

    A member whose CRC32 trailer field differs from the CRC32 of its decompressed data.
    """
    path = _write(tmp_path / "crc.nii.gz", _flip(_member(_IMAGE), _CRC32_OFFSET))
    assert check_nifti_input(path) == (TRUNCATED,)


def test_corrupt_data_of_full_length_is_flagged(tmp_path):
    """REQ-NTUI-BDRABCZUK-B8EA0B45F6DE.

    Stored (level 0) deflate blocks with one voxel byte changed: the right length, a CRC32 mismatch.
    """
    stored = _member(_IMAGE, compresslevel=0)
    path = _write(tmp_path / "corrupt.nii.gz", _flip(stored, len(stored) // 2))
    assert check_nifti_input(path) == (TRUNCATED,)


def test_crc32_mismatch_in_member_past_expected_size_is_flagged(tmp_path):
    """REQ-NTUI-BDRABCZUK-B8EA0B45F6DE: a second member, after the expected bytes, whose CRC32 field is wrong."""
    data = _member(_IMAGE) + _flip(_member(b"tail" * 16), _CRC32_OFFSET)
    path = _write(tmp_path / "tail.nii.gz", data)
    assert check_nifti_input(path) == (TRUNCATED,)


def test_isize_field_mismatch_is_flagged(tmp_path):
    """REQ-NTUI-BDRABCZUK-4201A811020B.

    A member whose ISIZE trailer field differs from its decompressed size modulo 2^32.
    """
    path = _write(tmp_path / "isize.nii.gz", _flip(_member(_IMAGE), _ISIZE_OFFSET))
    assert check_nifti_input(path) == (TRUNCATED,)


def test_intact_two_member_file_passes(tmp_path):
    """REQ-NTUI-BDRABCZUK-4201A811020B, negative control.

    Each member's ISIZE holds that member's size, not the file's total, and the file passes.
    """
    path = _write(tmp_path / "two.nii.gz", _member(_IMAGE[:_SPLIT]) + _member(_IMAGE[_SPLIT:]))
    assert check_nifti_input(path) == ()


@pytest.mark.parametrize("missing", range(1, _TRAILER_BYTES + _DEFLATE_TAIL_BYTES + 1))
def test_missing_trailer_bytes_are_flagged(tmp_path, missing):
    """REQ-NTUI-BDRABCZUK-8A86D90BFDAC.

    The last member lacks ``missing`` bytes at its end, so one or more of its 8 trailer bytes.
    """
    path = _write(tmp_path / "cut.nii.gz", _member(_IMAGE)[:-missing])
    assert check_nifti_input(path) == (TRUNCATED,)


@pytest.mark.parametrize(
    "tail",
    [b"junk", b"\x01", b"\x00\x00\x00\x00junk"],
    ids=["text", "one_byte", "after_zero_padding"],
)
def test_non_gzip_bytes_after_last_member_are_flagged(tmp_path, tail):
    """REQ-NTUI-BDRABCZUK-78FBE3284219.

    After the trailer of the last member, a non-zero byte that starts no gzip member (after zero bytes or not).
    """
    path = _write(tmp_path / "junk.nii.gz", _member(_IMAGE) + tail)
    assert check_nifti_input(path) == (TRUNCATED,)


def test_zero_padding_after_last_member_passes(tmp_path):
    """REQ-NTUI-BDRABCZUK-78FBE3284219, negative control: zero bytes after the last member are accepted."""
    path = _write(tmp_path / "padded.nii.gz", _member(_IMAGE) + bytes(16))
    assert check_nifti_input(path) == ()


@pytest.fixture
def qc_dirs(tmp_path):
    """Return (input_dir, output_dir), both existing."""
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    return input_dir, output_dir


def test_stage_gives_qc_0_to_crc32_mismatch(qc_dirs):
    """REQ-NTUI-BDRABCZUK-2E4DED96740D, REQ-NTUI-BDRABCZUK-B8EA0B45F6DE.

    No --trailer-input-check: a CRC32 mismatch gets qc 0 with the reason truncated, a good sibling qc 1.
    """
    input_dir, output_dir = qc_dirs
    _write_nifti(input_dir / "good.nii.gz")
    _write(input_dir / "bad.nii.gz", _flip(_member(_IMAGE), _CRC32_OFFSET))
    _run_stage(input_dir, output_dir)
    qc = _qc_by_id(output_dir)
    assert qc["good"] == (1, "")
    assert qc["bad"] == (0, TRUNCATED)
