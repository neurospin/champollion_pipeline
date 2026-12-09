"""Pytest fixtures shared by the input kind test files.

Import a fixture by name in the test module that requests it (``from tests.input_kind_fixtures import read_folders``);
pytest then finds it in that module's namespace.
"""

import os

import pytest

from tests.main_input_autodetect_harness import _main_module_under_test

# The one-file NIfTI header reader, and the batch reader stage 1 calls (its spawned workers would not see a
# replaced one-file reader, so stage 1 is replaced at its batch call, TASK-NTUI-BDRABCZUK-716A6391875C).
HEADER_READER = "champollion_pipeline.utils.nifti_check.check_nifti_input"
STAGE1_HEADER_BATCH_READER = "champollion_pipeline.generate_morphologist_graphs.check_nifti_inputs"


@pytest.fixture
def read_folders(monkeypatch) -> list[str]:
    """Record, in read order, each folder passed to os.scandir."""
    folders: list[str] = []
    real_scandir = os.scandir

    def recording_scandir(path="."):
        folders.append(os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", recording_scandir)
    return folders


@pytest.fixture
def main_module(monkeypatch, tmp_path):
    """main.py loaded as a module for one test, by the autodetect harness."""
    return _main_module_under_test(monkeypatch, tmp_path)


@pytest.fixture
def header_reads(monkeypatch) -> list[str]:
    """Replace the NIfTI header reader where main.py and stage 1 reach it; return the paths it was asked to read."""
    reads: list[str] = []

    def record_read(path, *_args, **_kwargs):
        reads.append(str(path))
        return ()

    def record_batch_read(paths, *_args, **_kwargs):
        return [record_read(path) for path in paths]

    monkeypatch.setattr(HEADER_READER, record_read)
    monkeypatch.setattr(STAGE1_HEADER_BATCH_READER, record_batch_read)
    return reads
