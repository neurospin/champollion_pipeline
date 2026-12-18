"""champollion-pipeline --plan: what a run would do, without running it.

In sequential mode, build_plan assembles the plan as one JSON object from read-only entry points of other modules: the
run's input kind, its path fields, the stages it would execute, the input QC rows of its first stage (stage 1 or
stage 2 only), the subjects passing them and the open acquisition choices. It writes no file, runs no stage and reads
no standard input. With --auto the acquisition choices are the picks --auto makes, and the input QC rows follow the
acquisition, BIDS filter, labelling set and graph folder picks of the --auto run.

In streaming mode, --plan lists the scans that would run and processes none: plan_streaming_acquisitions and
log_streaming_choices name the subject folders left undecided (with --auto, the picks), and the streaming runner's dry
run lists the scans; child_stdout_to_stderr keeps the runner's child processes off standard output.

cli.py adds the option right after --describe-options and refuses --dry-run, which --plan replaced
(is_dry_run_given, DRY_RUN_REMOVED_TEXT, exit 2).
"""

import argparse
import dataclasses
import json
import logging
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from contextvars import ContextVar
from typing import TextIO

from champollion_utils.logger import OUTPUT

from champollion_pipeline._stage_base import PipelineStage
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.models.source_probe import probe_models_source
from champollion_pipeline.pipeline_stages import _compute_models_source
from champollion_pipeline.scan_choice import plan_acquisitions
from champollion_pipeline.scan_choice_graphs import plan_graphs
from champollion_pipeline.utils.input_kind import InputKind
from champollion_pipeline.utils.scan_choices import ScanChoice

PLAN_OPTION = "--plan"
SCHEMA_VERSION = 1
PLAN_HELP = (
    "Print the input kind, paths, stages, subjects, input QC and stage 4 models entry (source, type, reachable, found: "
    "one Hugging Face metadata request, no model download) of this run as one JSON object (schema_version 1) without "
    "running any stage or writing any file, then exit; in streaming mode, list the scans that would run instead, "
    "processing none, and log the models entry"
)
PATH_FIELDS = (
    "datasets_root",
    "morphologist_graphs",
    "path_to_graph",
    "cortical_tiles_output",
    "crops_path",
    "embeddings_path",
    "snapshots_path",
    "outputs_path",
    "path_sk_with_hull",
)
MORPHOLOGIST_STAGE = "generate_morphologist_graphs"
CORTICAL_TILES_STAGE = "run_cortical_tiles"
INPUT_QC_STAGES = (MORPHOLOGIST_STAGE, CORTICAL_TILES_STAGE)
MODELS_STAGE = "generate_embeddings"  # stage 4, whose models source the models entry describes
STREAMING_MODELS_RECORD = "plan: models %s"
OUTPUTS_FIELD = "outputs_path"  # the one PATH_FIELDS field of the PipelineConfig, not of config.dataset
PIPELINE_LOGGER = "champollion_pipeline"
DRY_RUN_OPTION = "--dry-run"
ARGV_END = "--"
DRY_RUN_REMOVED_TEXT = (
    "--dry-run is no longer an option: --plan replaced it (sequential mode: the plan of the run as one JSON object; "
    "streaming mode: the scans that would run); nothing was run."
)

logger = logging.getLogger(__name__)

# The real standard output while a planning_stdout() block runs; None outside any.
_REAL_STDOUT: ContextVar[TextIO | None] = ContextVar("plan_real_stdout", default=None)


def add_plan_option(parser: argparse.ArgumentParser) -> None:
    """Add --plan (store_true, dest plan, default False)."""
    parser.add_argument(PLAN_OPTION, action="store_true", help=PLAN_HELP)


def is_dry_run_given(argv: Sequence[str]) -> bool:
    """True when argv holds --dry-run (or --dry-run=...) before the first "--" token."""
    for token in argv:
        if token == ARGV_END:
            return False
        if token == DRY_RUN_OPTION or token.startswith(DRY_RUN_OPTION + "="):
            return True
    return False


def plan_streaming_acquisitions(config: PipelineConfig) -> dict[str, list[str]]:
    """The undecided subject folders of a streaming run, each with its acquisition folder names ({} in BIDS mode)."""
    if config.dataset.bids:
        return {}
    streaming = dataclasses.replace(config, stages={**config.stages, CORTICAL_TILES_STAGE: True})
    return plan_acquisitions(streaming).open_choices


def log_streaming_choices(choices: Mapping[str, Sequence[str]], *, auto: bool) -> None:
    """One OUTPUT record per undecided subject folder: its acquisition folders, or with auto the --auto pick."""
    for subject, names in choices.items():
        if auto:
            logger.log(OUTPUT, "plan: subject folder %s: --auto picks acquisition folder %s", subject, names[0])
        else:
            logger.log(OUTPUT, "plan: subject folder %s undecided: acquisition folders %s", subject, ", ".join(names))


def compute_plan_models(config: PipelineConfig, stages: Sequence[str]) -> dict[str, object] | None:
    """The models entry: None without MODELS_STAGE in stages (no request), else the probe of the stage 4 source."""
    if MODELS_STAGE not in stages:
        return None
    dataset = config.dataset
    token = dataset.hf_token if dataset.hf_enabled and dataset.hf_token else None
    return probe_models_source(_compute_models_source(config), dataset.masks_version, token=token)


def log_streaming_models(config: PipelineConfig) -> dict[str, object]:
    """One OUTPUT record holding the models entry of a streaming run as JSON; returns the entry."""
    models = compute_plan_models(config, (MODELS_STAGE,))
    logger.log(OUTPUT, STREAMING_MODELS_RECORD, json.dumps(models))
    return models


@contextmanager
def child_stdout_to_stderr() -> Iterator[None]:
    """Within the block file descriptor 1 duplicates descriptor 2, so child processes write to standard error."""
    _flush_std_streams()
    try:
        saved = os.dup(1)
    except OSError:
        yield
        return
    os.dup2(2, 1)
    try:
        yield
    finally:
        _flush_std_streams()
        os.dup2(saved, 1)
        os.close(saved)


def _flush_std_streams() -> None:
    """Flush the interpreter's original standard output and error, each when it exists."""
    for stream in (sys.__stdout__, sys.__stderr__):
        if stream is not None:
            stream.flush()


@contextmanager
def planning_stdout() -> Iterator[TextIO]:
    """Within the block standard output goes to standard error; yields the real standard output.

    Nested blocks yield the standard output the outermost one found, so cli can guard the whole --plan run (the
    records logged before the plan is built included) and still write the plan to the real stream.
    """
    real = _REAL_STDOUT.get() or sys.stdout
    token = _REAL_STDOUT.set(real)
    try:
        with redirect_stdout(sys.stderr):
            yield real
    finally:
        _REAL_STDOUT.reset(token)


def compute_plan_paths(config: PipelineConfig) -> dict[str, object]:
    """Each PATH_FIELDS field mapped to its value in config (outputs_path from the PipelineConfig)."""
    dataset = config.dataset
    return {
        field: getattr(config, field) if field == OUTPUTS_FIELD else getattr(dataset, field) for field in PATH_FIELDS
    }


def compute_input_qc(
    config: PipelineConfig,
    stages: Sequence[str],
    registry: Mapping[str, type[PipelineStage]],
    choices: Mapping[str, ScanChoice] | None = None,
) -> list[dict[str, object]] | None:
    """The input QC rows the first stage would write (stage 1 or 2 first), else None.

    choices, when not None, stands in for the answers file choose_scans would write (stage 2 only).
    """
    if not stages or stages[0] not in INPUT_QC_STAGES:
        return None
    stage = registry[stages[0]](name=stages[0], config=config, logger=logging.getLogger(PIPELINE_LOGGER))
    if not stage.validate():
        return []
    script = stage.create_script()
    try:
        script.parse_args(stage.build_args())
    except SystemExit:
        return []
    if stages[0] == CORTICAL_TILES_STAGE:
        return script.compute_input_qc_rows(choices)
    return script.compute_input_qc_rows()


def compute_subjects(rows: list[dict[str, object]] | None) -> list[str] | None:
    """The participant_id of each qc 1 row, in row order, once; None for None."""
    if rows is None:
        return None
    return list(dict.fromkeys(str(row["participant_id"]) for row in rows if row["qc"] == 1))


def build_plan(
    config: PipelineConfig,
    kind: InputKind | None,
    stages: Sequence[str],
    registry: Mapping[str, type[PipelineStage]],
) -> dict[str, object]:
    """The plan: schema_version, input_kind, paths, stages, input_qc, subjects, acquisition_choices, models."""
    acquisitions = plan_acquisitions(config)
    graph_lines = plan_graphs(config, acquisitions.choices)
    choices = acquisitions.choices if graph_lines is None else graph_lines
    input_qc = compute_input_qc(config, stages, registry, choices)
    result: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "input_kind": None if kind is None else kind.value,
        "paths": compute_plan_paths(config),
        "stages": list(stages),
        "input_qc": input_qc,
        "subjects": compute_subjects(input_qc),
        "acquisition_choices": acquisitions.open_choices,
        "models": compute_plan_models(config, stages),
    }
    assert result["schema_version"] == 1, 'plan_mode.build_plan post: result["schema_version"] == 1'
    return result


def write_plan(plan: dict[str, object], stream: TextIO) -> None:
    """Write the plan to stream as JSON indented by 2 spaces with a final newline, then flush."""
    stream.write(json.dumps(plan, indent=2) + "\n")
    stream.flush()
