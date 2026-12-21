#!/usr/bin/env python3
"""
File contracts a batch GUI reads: the names it parses from disk, pinned by literal values.

A GUI never imports the pipeline: it opens the QC TSV files, the crop marker and the derivatives folders by
name. These tests fail when one of those names changes, so a rename is a decision and not a side effect.
Every expected value below is written out, never taken from the constant it checks.

Pins only what the stage tests do not already cover: the per-stage QC file names, the shared column names,
the crop marker name and format, and the derivatives folder names. Stage QC schemas belong to the NTUI Tasks.
"""

import importlib
from pathlib import Path

import pytest

from champollion_pipeline.utils import qc_report
from champollion_pipeline.utils.cortical_tiles_config import read_marker_names, write_marker_names
from champollion_pipeline.utils.region_masks import REGION_MODEL_NAMES

QC_FILE_NAMES = [
    ("champollion_pipeline.generate_morphologist_graphs", "INPUT_QC_FILENAME", "input_qc.tsv"),
    ("champollion_pipeline.run_cortical_tiles", "INPUT_QC_FILENAME", "input_qc.tsv"),
    ("champollion_pipeline.run_cortical_tiles", "TRANSFORM_QC_FILENAME", "transform_qc.tsv"),
    ("champollion_pipeline.run_cortical_tiles", "OUTPUT_QC_FILENAME", "output_qc.tsv"),
    ("champollion_pipeline.run_cortical_tiles_whole_brain", "LABELLING_QC_FILENAME", "labelling_qc.tsv"),
    ("champollion_pipeline.run_cortical_tiles_inputs", "CROP_QC_FILENAME", "crop_qc.tsv"),
    ("champollion_pipeline.generate_champollion_config", "INPUT_QC_FILENAME", "input_qc.tsv"),
    ("champollion_pipeline.generate_champollion_config", "OUTPUT_QC_FILENAME", "output_qc.tsv"),
    ("champollion_pipeline.models.embeddings_qc", "OUTPUT_QC_FILENAME", "output_qc.tsv"),
    ("champollion_pipeline.put_together_embeddings", "INPUT_QC_FILENAME", "input_qc.tsv"),
    ("champollion_pipeline.snapshot_types.input_qc", "QC_FILENAME", "input_qc.tsv"),
    ("champollion_pipeline.snapshot_types.output_qc", "OUTPUT_QC_FILENAME", "output_qc.tsv"),
]

LAYOUT_NAMES = [
    ("DERIVATIVES_DIRNAME", "derivatives"),
    ("CHAMPOLLION_DERIVATIVES_FOLDER", "champollion_V1"),
    ("CONFIGS_SUBFOLDER", "configs"),
    ("REGION_EMBEDDINGS_SUBFOLDER", "region_embeddings"),
    ("COMBINED_EMBEDDINGS_SUBFOLDER", "embeddings"),
    ("SNAPSHOTS_SUBFOLDER", "snapshots"),
    ("MORPHOLOGIST_DERIVATIVES_FOLDER", "morphologist-6.0"),
    ("CORTICAL_TILES_DERIVATIVES_PREFIX", "cortical_tiles-"),
    ("RUN_LOG_DIRNAME", ".log"),
]


def _header(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()[0].split("\t")


@pytest.mark.parametrize(("module", "attribute", "expected"), QC_FILE_NAMES)
def test_qc_file_name(module, attribute, expected):
    assert getattr(importlib.import_module(module), attribute) == expected


def test_qc_column_names():
    assert (qc_report.ID_COLUMN, qc_report.QC_COLUMN, qc_report.REASON_COLUMN) == ("participant_id", "qc", "reason")
    assert (qc_report.CHECK_COLUMN, qc_report.ACQUISITION_COLUMN) == ("check", "acquisition")
    assert qc_report.REASON_SEPARATOR == ";"


def test_per_subject_report_header(tmp_path):
    path = tmp_path / "input_qc.tsv"
    qc_report.write_qc_tsv(path, [{"participant_id": "sub-1", "qc": 1}])
    assert _header(path) == ["participant_id", "qc", "reason"]


def test_per_subject_report_header_with_extra_columns_between_qc_and_reason(tmp_path):
    path = tmp_path / "labelling_qc.tsv"
    rows = [{"participant_id": "sub-1", "qc": 1, "labelled_L": 1, "labelled_R": 1}]
    qc_report.write_qc_tsv(path, rows, extra_columns=("labelled_L", "labelled_R"))
    assert _header(path) == ["participant_id", "qc", "labelled_L", "labelled_R", "reason"]


def test_per_scan_report_header_with_acquisition(tmp_path):
    path = tmp_path / "input_qc.tsv"
    rows = [{"participant_id": "sub-1", "qc": 0, "acquisition": "a"}]
    qc_report.write_qc_tsv(path, rows, extra_columns=("acquisition",))
    assert _header(path) == ["participant_id", "qc", "acquisition", "reason"]


def test_per_run_report_header(tmp_path):
    path = tmp_path / "output_qc.tsv"
    qc_report.write_run_qc_tsv(path, [{"check": "any", "qc": 1}])
    assert _header(path) == ["check", "qc", "reason"]


def test_qc_values_are_written_as_zero_or_one(tmp_path):
    path = tmp_path / "input_qc.tsv"
    qc_report.write_qc_tsv(path, [{"participant_id": "a", "qc": True}, {"participant_id": "b", "qc": 0}])
    assert [line.split("\t")[1] for line in path.read_text(encoding="utf-8").splitlines()[1:]] == ["1", "0"]


def test_crop_marker_name_and_format(tmp_path):
    crops = tmp_path / "crops" / "v" / "2mm"
    names = list(REGION_MODEL_NAMES[:2])
    marker = write_marker_names(str(crops), names)
    assert Path(marker).name == "crops_complete.marker"
    assert Path(marker).read_text(encoding="utf-8").splitlines() == names
    assert read_marker_names(str(crops)) == frozenset(names)


@pytest.mark.parametrize(("attribute", "expected"), LAYOUT_NAMES)
def test_derivatives_layout_name(attribute, expected):
    layout = importlib.import_module("champollion_pipeline.derivatives_layout")
    assert getattr(layout, attribute) == expected


def test_cortical_tiles_derivatives_folder():
    lib = importlib.import_module("champollion_pipeline.utils.lib")
    assert lib.DERIVATIVES_FOLDER.startswith("cortical_tiles-")
    assert lib.DERIVATIVES_FOLDER == "cortical_tiles-" + lib.CORTICAL_TILES_VERSION
