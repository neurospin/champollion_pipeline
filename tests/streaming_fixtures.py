"""Builders for the synthetic StreamingSettings and DatasetConfig shared by the streaming tests.

Names only: nothing here runs a stage. Used by test_streaming_worker, test_streaming_stages and
test_streaming_morphologist_qc (TASK-ARGDISC-BDRABCZUK-FF8024571CB5).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from champollion_pipeline.config import DatasetConfig
from champollion_pipeline.file_indexer import ScanId
from champollion_pipeline.streaming.settings import StreamingSettings


def make_settings(tmp_path: Path, subjects_dir: Path) -> StreamingSettings:
    """Return a two-worker StreamingSettings reading <subjects_dir>, writing below tmp_path."""
    return StreamingSettings(
        subjects_dir=str(subjects_dir),
        output_dir=str(tmp_path / "out"),
        log_dir=str(tmp_path / "logs"),
        n_workers=2,
    )


def make_scan_settings(tmp_path: Path, scans: Iterable[ScanId]) -> StreamingSettings:
    """Create <tmp_path>/subjects/<path_prefix> for each scan; return the settings reading that folder."""
    subjects = tmp_path / "subjects"
    for scan in scans:
        (subjects / scan.path_prefix).mkdir(parents=True)
    return make_settings(tmp_path, subjects)


def make_dataset(tmp_path: Path, **extra: str) -> DatasetConfig:
    """Return a synthetic DatasetConfig with an empty morphologist folder; extra fields pass through."""
    morphologist = tmp_path / "morphologist"
    morphologist.mkdir()
    return DatasetConfig(
        name="synthetic",
        morphologist_graphs=str(morphologist),
        cortical_tiles_output=str(tmp_path / "derivatives"),
        **extra,
    )
