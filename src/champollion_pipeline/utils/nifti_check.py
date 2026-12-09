"""Header-level QC of raw NIfTI input files, one file or a batch over processes, standard library only.

check_nifti_input reads the NIfTI-1 or NIfTI-2 header (plain or gzip, either
byte order) and reports which checks fail: unreadable header, not a 3-D
volume, invalid geometry, or truncated voxel data. No nibabel, numpy or soma
import, so it runs in every pixi environment. check_nifti_input_by_trailer
gives the same answer from a gzip file's ISIZE trailer when that trailer equals
the expected size, and the full check otherwise. check_nifti_inputs runs one of
the two over a list of files in spawned worker processes and returns the results
in input order.
"""

import gzip
import math
import multiprocessing
import os
import signal
import struct
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import BinaryIO

UNREADABLE_HEADER = "unreadable_header"
NOT_3D = "not_3d"
INVALID_GEOMETRY = "invalid_geometry"
TRUNCATED = "truncated"

_GZIP_MAGIC = b"\x1f\x8b"
_HEADER_SIZE = 540
_CHUNK_SIZE = 1 << 20
_READ_ERRORS = (OSError, EOFError, zlib.error, struct.error)
# Spawned, not forked, workers: the parent may hold logging locks or threads; a worker imports only this module.
_SPAWN_CONTEXT = multiprocessing.get_context("spawn")
# One file per pool task: a file costs about 187 ms, so the IPC is negligible and no large file queues behind another.
_CHUNK_FILES = 1
# gzip ISIZE: the uncompressed size modulo 2^32 of the last member, in the last four bytes of the file.
_ISIZE_BYTES = 4
_ISIZE_LIMIT = 1 << 32


def _read_up_to(stream: BinaryIO, size: int) -> bytes:
    """Read ``size`` bytes, or fewer at end of stream."""
    data = b""
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            break
        data += chunk
    return data


def _parse_header(head: bytes) -> tuple[list[int], int, list[float], float] | None:
    """Return (dim, bitpix, pixdim, vox_offset), or None when ``head`` is no NIfTI-1/2 single-file header."""
    for order in ("<", ">"):
        if len(head) < 4:
            return None
        sizeof_hdr = struct.unpack_from(f"{order}i", head, 0)[0]
        if sizeof_hdr == 348 and len(head) >= 348 and head[344:348] == b"n+1\x00":
            return (
                list(struct.unpack_from(f"{order}8h", head, 40)),
                struct.unpack_from(f"{order}h", head, 72)[0],
                list(struct.unpack_from(f"{order}8f", head, 76)),
                struct.unpack_from(f"{order}f", head, 108)[0],
            )
        if sizeof_hdr == 540 and len(head) >= 540 and head[4:8] == b"n+2\x00":
            return (
                list(struct.unpack_from(f"{order}8q", head, 16)),
                struct.unpack_from(f"{order}h", head, 14)[0],
                list(struct.unpack_from(f"{order}8d", head, 104)),
                float(struct.unpack_from(f"{order}q", head, 168)[0]),
            )
    return None


def _expected_size(dim: list[int], bitpix: int, vox_offset: float) -> float:
    """Return vox_offset + prod(dim[1..nd]) * bitpix / 8, as a float."""
    nd = min(max(dim[0], 0), 7)
    return vox_offset + math.prod(dim[1 : nd + 1]) * bitpix / 8


def _count_gzip_bytes(stream: BinaryIO, already: int, needed: float) -> int:
    """Count decompressed bytes, from ``already``, until ``needed`` is reached or the stream ends or breaks."""
    available = already
    target = math.ceil(needed)
    try:
        while available < target:
            chunk = stream.read(min(_CHUNK_SIZE, target - available))
            if not chunk:
                break
            available += len(chunk)
    except _READ_ERRORS:
        pass
    return available


def _reasons(dim: list[int], pixdim: list[float], expected: float, available: int) -> tuple[str, ...]:
    """Return the failed checks among NOT_3D, INVALID_GEOMETRY, TRUNCATED, in that order."""
    nd = min(max(dim[0], 0), 7)
    reasons = []
    if dim[0] < 3 or math.prod(dim[4 : nd + 1]) > 1:
        reasons.append(NOT_3D)
    if any(dim[i] < 1 or not (math.isfinite(pixdim[i]) and pixdim[i] > 0) for i in (1, 2, 3)):
        reasons.append(INVALID_GEOMETRY)
    if available < expected:
        reasons.append(TRUNCATED)
    return tuple(reasons)


def check_nifti_input(path: str | os.PathLike) -> tuple[str, ...]:
    """Return the failed QC reasons of one NIfTI file; ``()`` when it passes every check.

    ``(UNREADABLE_HEADER,)`` when no NIfTI-1/2 single-file header can be read
    (no other check runs); otherwise the failed subset of
    ``(NOT_3D, INVALID_GEOMETRY, TRUNCATED)`` in that order. Never raises for
    the file's content or for an error while reading it.
    """
    try:
        with open(path, "rb") as handle:
            if _read_up_to(handle, 2) == _GZIP_MAGIC:
                handle.seek(0)
                with gzip.GzipFile(fileobj=handle, mode="rb") as stream:
                    head = _read_up_to(stream, _HEADER_SIZE)
                    header = _parse_header(head)
                    if header is None:
                        return (UNREADABLE_HEADER,)
                    dim, bitpix, pixdim, vox_offset = header
                    expected = _expected_size(dim, bitpix, vox_offset)
                    available = _count_gzip_bytes(stream, len(head), expected) if math.isfinite(expected) else 0
            else:
                handle.seek(0)
                header = _parse_header(_read_up_to(handle, _HEADER_SIZE))
                if header is None:
                    return (UNREADABLE_HEADER,)
                dim, bitpix, pixdim, vox_offset = header
                expected = _expected_size(dim, bitpix, vox_offset)
                available = os.fstat(handle.fileno()).st_size
    except _READ_ERRORS:
        return (UNREADABLE_HEADER,)
    return _reasons(dim, pixdim, expected, available)


def _reasons_by_trailer(path: str | os.PathLike) -> tuple[str, ...] | None:
    """The reasons of a gzip file whose ISIZE trailer equals its expected size, rounded up, below 2^32; else None.

    Reads the gzip magic, the decompressed header (one read buffer of the gzip module) and the last four bytes of
    the raw file; never the rest of the voxel data. None for every file the trailer cannot judge.
    """
    try:
        with open(path, "rb") as handle:
            if _read_up_to(handle, 2) != _GZIP_MAGIC:
                return None
            handle.seek(0)
            with gzip.GzipFile(fileobj=handle, mode="rb") as stream:
                header = _parse_header(_read_up_to(stream, _HEADER_SIZE))
            if header is None:
                return None
            dim, bitpix, pixdim, vox_offset = header
            expected = _expected_size(dim, bitpix, vox_offset)
            if not math.isfinite(expected) or not 0 <= math.ceil(expected) < _ISIZE_LIMIT:
                return None
            handle.seek(-_ISIZE_BYTES, os.SEEK_END)
            trailer = _read_up_to(handle, _ISIZE_BYTES)
    except _READ_ERRORS:
        return None
    if len(trailer) != _ISIZE_BYTES or struct.unpack("<I", trailer)[0] != math.ceil(expected):
        return None
    return _reasons(dim, pixdim, expected, math.ceil(expected))


def check_nifti_input_by_trailer(path: str | os.PathLike) -> tuple[str, ...]:
    """check_nifti_input of one file, judging a gzip file's voxel data by its ISIZE trailer when it can.

    A gzip file whose last four bytes (ISIZE, little-endian) equal its expected size, rounded up, below 2^32 is not
    truncated, and its voxel data is never decompressed. Every other path (no gzip magic, unopenable, unreadable
    header, expected size of 2^32 bytes or more, a different trailer) gets check_nifti_input(path), run after the
    file is closed. Blind spot: a deflate stream damaged before an intact trailer, or a cut whose last four bytes
    equal the expected size by chance, is not flagged truncated. Never raises for the file's content.
    """
    reasons = _reasons_by_trailer(path)
    return check_nifti_input(path) if reasons is None else reasons


def compute_input_check_workers(njobs: int | None, n_files: int) -> int:
    """Number of processes of an input check of ``n_files`` files.

    Args:
        njobs: requested number of processes; None takes the CPU count (1 when it is unknown).
        n_files: number of files to check.

    Returns:
        min(n_files, njobs). O(1).
    """
    requested = njobs if njobs is not None else (os.cpu_count() or 1)
    return min(n_files, requested)


def _ignore_sigint() -> None:
    """Worker initializer: Ctrl-C reaches only the parent, which shuts the pool down."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _check_in_pool(
    paths: Sequence[str | os.PathLike], workers: int, check: Callable[[str | os.PathLike], tuple[str, ...]]
) -> list[tuple[str, ...]]:
    """``check`` (a module-level function) of each path over ``workers`` spawned processes, in ``paths`` order.

    The pool is shut down in ``finally``, cancelling the files not started yet, so an interrupt or a broken pool
    propagates once the files in flight are done; nothing is returned then.
    """
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=_SPAWN_CONTEXT, initializer=_ignore_sigint)
    try:
        return list(pool.map(check, paths, chunksize=_CHUNK_FILES))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def check_nifti_inputs(
    paths: Sequence[str | os.PathLike], njobs: int | None = None, by_trailer: bool = False
) -> list[tuple[str, ...]]:
    """Return check_nifti_input (or check_nifti_input_by_trailer) of each path, in ``paths`` order, in parallel.

    Args:
        paths: the files to check.
        njobs: requested number of processes (None: the CPU count); see compute_input_check_workers.
        by_trailer: check each path with check_nifti_input_by_trailer instead of check_nifti_input.

    Returns:
        One reason tuple per path, in ``paths`` order. One worker (or none) checks in the calling process, without a
        pool. A worker ended from outside raises concurrent.futures.process.BrokenProcessPool. O(len(paths)) checks.
    """
    check = check_nifti_input_by_trailer if by_trailer else check_nifti_input
    workers = compute_input_check_workers(njobs, len(paths))
    if workers <= 1:
        return [check(path) for path in paths]
    return _check_in_pool(paths, workers, check)
