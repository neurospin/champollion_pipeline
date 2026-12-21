"""The input path a config-less default dataset folder records (TASK-OUTDEFAULT-BDRABCZUK-353DCB6F2AC9).

Under the config-less default root <data_path>/<dataset name> (no --config, OUTPUT, --output-path or
--datasets-root), the first run records the real path of its input in
<datasets_root>/derivatives/champollion_pipeline_input.txt, one UTF-8 line. The same input resumes there; another
input under the same dataset name is a usage error naming both input paths and --dataset-name.
"""

import argparse
import os

from champollion_pipeline.cli_options import ArgumentConflictError
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.derivatives_layout import DERIVATIVES_DIRNAME

INPUT_RECORD_FILENAME = "champollion_pipeline_input.txt"


class DatasetInputConflict(ArgumentConflictError):
    """The config-less default dataset folder records another input path; usage error, str(error) is the ERROR."""


def compute_input_record_path(datasets_root: str) -> str:
    """The record file of a dataset folder: <datasets_root>/derivatives/champollion_pipeline_input.txt."""
    return os.path.join(datasets_root, DERIVATIVES_DIRNAME, INPUT_RECORD_FILENAME)


def find_recorded_input(datasets_root: str) -> str | None:
    """The input path the dataset folder records; None when the record file is missing or blank."""
    try:
        with open(compute_input_record_path(datasets_root), encoding="utf-8") as record:
            recorded = record.read().strip()
    except FileNotFoundError:
        return None
    return recorded or None


def check_dataset_input(datasets_root: str, input_path: str) -> None:
    """Raise DatasetInputConflict when the folder records an input whose path differs from realpath(input_path)."""
    recorded = find_recorded_input(datasets_root)
    if recorded is None or os.path.realpath(input_path) == recorded:
        return
    raise DatasetInputConflict(
        f"the dataset folder {datasets_root} holds the outputs of the input path {recorded}, not of {input_path}: "
        "give --dataset-name NAME to write this run to another dataset folder"
    )


def ensure_dataset_input_record(config: PipelineConfig, args: argparse.Namespace) -> None:
    """Config-less default root, no --plan: check the input, then record it when the folder records none."""
    if args.config or args.datasets_root is not None or args.plan or not config.dataset.input_path:
        return
    datasets_root = config.dataset.datasets_root
    check_dataset_input(datasets_root, config.dataset.input_path)
    if find_recorded_input(datasets_root) is not None:
        return
    record_path = compute_input_record_path(datasets_root)
    os.makedirs(os.path.dirname(record_path), exist_ok=True)
    with open(record_path, "w", encoding="utf-8") as record:
        record.write(os.path.realpath(config.dataset.input_path) + "\n")
