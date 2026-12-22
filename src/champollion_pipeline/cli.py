"""
Champollion Pipeline Orchestrator

This is the main entry point for the Champollion pipeline.
It orchestrates all pipeline stages using a simple configuration management system.

Usage:
    # Run the default config (enables only generate_embeddings)
    python main.py

    # Run the full pipeline (all stages; needs a config file)
    python main.py --config configs/my_config.yaml --enable-all-stages

    # Run with specific config file
    python main.py --config configs/my_config.yaml

    # Run specific stages only
    python main.py --stages generate_embeddings put_together_embeddings

    # Config-less run: infer every path from the input, run stages 1-6 (T1 files) or 2-6 (Morphologist outputs)
    python main.py /data/my_dataset

    # Read HF_TOKEN and the CHAMPOLLION_* variables from ./.env (a bare --env goes after INPUT)
    python main.py /data/my_dataset --env

    # Run with overrides
    python main.py --dataset-name test_data --verbose
"""

import argparse
import functools
import logging
import os
import sys
from collections.abc import Callable
from collections.abc import Iterator as Iterator
from contextlib import AbstractContextManager, nullcontext
from contextlib import contextmanager as contextmanager
from pathlib import Path
from types import ModuleType
from typing import ClassVar

from champollion_utils.process import active_profiling, start_profiling
from champollion_utils.script_builder import ScriptBuilder as ScriptBuilder
from champollion_utils.update_check import check_for_updates

from champollion_pipeline import replay_config
from champollion_pipeline._stage_base import PARTIAL_STATUS, PipelineStage, StageIndexer
from champollion_pipeline._stage_base import StageResult as StageResult
from champollion_pipeline._stage_base import existing_dir as existing_dir
from champollion_pipeline.cli_options import ArgumentConflictError, apply_config_arguments, fold_path_arguments
from champollion_pipeline.cli_options import add_config_arguments as add_config_arguments
from champollion_pipeline.cli_options import add_path_arguments as add_path_arguments
from champollion_pipeline.cli_script import _HELP_EPILOG as _HELP_EPILOG
from champollion_pipeline.cli_script import _RUN_LOG_ROOT_MISSING_TEXT as _RUN_LOG_ROOT_MISSING_TEXT
from champollion_pipeline.cli_script import _USAGE_ERROR_STATUS as _USAGE_ERROR_STATUS
from champollion_pipeline.cli_script import AUTO_HELP as AUTO_HELP
from champollion_pipeline.cli_script import SCRIPT_DESCRIPTION as SCRIPT_DESCRIPTION
from champollion_pipeline.cli_script import SCRIPT_NAME, ChampollionPipeline
from champollion_pipeline.cli_script import RunLogRootMissing as RunLogRootMissing
from champollion_pipeline.cli_script import _auto_mode as _auto_mode
from champollion_pipeline.cli_script import _system_exit_status as _system_exit_status
from champollion_pipeline.config import (
    ConfigLoader,
    DatasetConfig,
    PipelineConfig,
    check_graph_selection_filters,
    graph_selection_filters,
)
from champollion_pipeline.dataset_input_record import check_dataset_input, ensure_dataset_input_record
from champollion_pipeline.derivatives_layout import compute_champollion_configs_root as compute_champollion_configs_root
from champollion_pipeline.derivatives_layout import compute_combined_embeddings_dir as compute_combined_embeddings_dir
from champollion_pipeline.derivatives_layout import compute_region_embeddings_dir as compute_region_embeddings_dir
from champollion_pipeline.derivatives_layout import compute_region_model_names as compute_region_model_names
from champollion_pipeline.derivatives_layout import compute_snapshots_dir as compute_snapshots_dir
from champollion_pipeline.env_file import EnvFileError as EnvFileError
from champollion_pipeline.env_file import add_env_argument as add_env_argument
from champollion_pipeline.env_file import apply_env_values, read_env_values
from champollion_pipeline.file_indexer.pipeline_checks import FileIndexStageIndexer
from champollion_pipeline.input_kind_choice import InputChoiceError as InputChoiceError
from champollion_pipeline.input_kind_choice import (
    check_input_kind_value,
    choose_input_kind,
    choose_subjects_folder,
    is_auto,
    prompts_off,
)
from champollion_pipeline.mask_version_checks import check_run_masks, compute_run_region_names
from champollion_pipeline.path_inference import DatasetRootNotInferable as DatasetRootNotInferable
from champollion_pipeline.path_inference import infer_paths, refresh_version_paths
from champollion_pipeline.pipeline_stages import _HF_REPO_ID_REQUIRED as _HF_REPO_ID_REQUIRED
from champollion_pipeline.pipeline_stages import (
    GenerateChampollionConfigStage,
    GenerateEmbeddingsStage,
    GenerateMorphologistGraphsStage,
    GenerateSnapshotsStage,
    PutTogetherEmbeddingsStage,
    RunCorticalTilesStage,
    _compute_models_source,
    _compute_morphologist_subjects_dir,
)
from champollion_pipeline.pipeline_stages import _compute_combined_output_dir as _compute_combined_output_dir
from champollion_pipeline.pipeline_stages import _compute_configs_dir as _compute_configs_dir
from champollion_pipeline.pipeline_stages import _compute_region_embeddings_source as _compute_region_embeddings_source
from champollion_pipeline.pipeline_stages import _compute_snapshots_embeddings_dir as _compute_snapshots_embeddings_dir
from champollion_pipeline.pipeline_stages import _compute_snapshots_output_dir as _compute_snapshots_output_dir
from champollion_pipeline.pipeline_stages import _compute_stage4_crops_dir as _compute_stage4_crops_dir
from champollion_pipeline.pipeline_stages import _scoped_env as _scoped_env
from champollion_pipeline.plan_mode import (
    build_plan,
    child_stdout_to_stderr,
    log_streaming_choices,
    log_streaming_models,
    plan_streaming_acquisitions,
    planning_stdout,
    write_plan,
)
from champollion_pipeline.process_setup import init_pipeline_process
from champollion_pipeline.removed_config_keys import settle_removed_config_keys
from champollion_pipeline.replay_config import write_replay_config
from champollion_pipeline.run_cancel import raise_if_cancelled, run_cancellable
from champollion_pipeline.run_masks import RunMasks, parse_given_region_masks, resolve_run_masks
from champollion_pipeline.run_status import ProgressPoll, RunStatusFile, stage_state
from champollion_pipeline.scan_choice import choose_scans, selected_acquisitions
from champollion_pipeline.scan_choice_graphs import choose_graphs
from champollion_pipeline.streaming import StreamingSettings
from champollion_pipeline.utils.cortical_tiles_config import compute_versioned_crops_dir as compute_versioned_crops_dir
from champollion_pipeline.utils.input_kind import InputKind
from champollion_pipeline.utils.input_kind import stage1_subjects_dir as stage1_subjects_dir
from champollion_pipeline.utils.lib import DERIVATIVES_FOLDER as DERIVATIVES_FOLDER
from champollion_pipeline.utils.lib import find_dataset_folder as find_dataset_folder
from champollion_pipeline.utils.region_masks import REGION_MASKS_OPTION, format_region_masks

logger = logging.getLogger("champollion_pipeline.main")

# Stage 1, skipped when the input already holds Morphologist outputs
_MORPHOLOGIST_STAGE = "generate_morphologist_graphs"
# Stage 4's Mask version checks: their loggers, and the text of each accepted-mismatch WARNING record.
_STAGE4_CHECKS_LOGGERS = (
    "champollion_pipeline.models.version_options",
    "champollion_pipeline.models.local_model_set_check",
)
_STAGE4_ACCEPTED_TEXT = "running anyway (--allow-version-mismatch)"

# ====================== Pipeline Orchestrator ======================


class PipelineOrchestrator:
    """Orchestrates the execution of pipeline stages."""

    # Stage registry mapping names to classes
    STAGE_REGISTRY: ClassVar[dict[str, type[PipelineStage]]] = {
        "generate_morphologist_graphs": GenerateMorphologistGraphsStage,
        "run_cortical_tiles": RunCorticalTilesStage,
        "generate_champollion_config": GenerateChampollionConfigStage,
        "generate_embeddings": GenerateEmbeddingsStage,
        "put_together_embeddings": PutTogetherEmbeddingsStage,
        "generate_snapshots": GenerateSnapshotsStage,
    }

    def __init__(self, config: PipelineConfig, indexer: StageIndexer | None = None):
        self.config = config
        self._indexer = indexer
        self.logger = self._setup_logger()
        self.stages: dict[str, PipelineStage] = {}
        self._register_stages()
        # Set by the caller after construction (the run_status.json writer of the run); None: no status file.
        self.run_status: RunStatusFile | None = None
        self._stage_exit_codes: dict[str, int] = {}

    def _setup_logger(self) -> logging.Logger:
        """Setup logging configuration."""
        logger = logging.getLogger("champollion_pipeline")
        logger.setLevel(getattr(logging, self.config.log_level))
        logger.handlers = []  # Clear existing handlers
        # Console output goes through the root logger's unified handlers (init_pipeline_process)
        logger.propagate = self.config.log_to_console

        # File handler
        if self.config.log_to_file:
            log_dir = replay_config.logs_folder(self.config)
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_dir / "pipeline.log")
            file_handler.setLevel(logging.DEBUG)
            formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        return logger

    def _register_stages(self):
        """Register all available pipeline stages."""
        for stage_name, stage_class in self.STAGE_REGISTRY.items():
            self.stages[stage_name] = stage_class(name=stage_name, config=self.config, logger=self.logger)

    def _get_enabled_stages(self) -> list[str]:
        """Get list of enabled stages in dependency order."""
        return _compute_enabled_stages(self.config)

    def _check_dependencies(self, stage_name: str, completed: list[str]) -> bool:
        """Check if stage dependencies are satisfied."""
        depends_on = self.config.dependencies.get(stage_name, [])

        for dep in depends_on:
            if self.config.stages.get(dep, False) and dep not in completed:
                self.logger.error(f"Stage '{stage_name}' depends on '{dep}' which hasn't completed")
                return False

        return True

    def _stage_indexer(self) -> StageIndexer:
        """The injected StageIndexer, else the default adapter built from the current config."""
        return self._indexer if self._indexer is not None else _default_stage_indexer(self.config)

    def _report_pre_stage(self, stage_name: str, stage: PipelineStage) -> None:
        """Ask the stage indexer to index the stage's input folders; no input folder: nothing."""
        if not stage.subject_input_dir():
            return
        self._stage_indexer().index_pre(stage_name, stage.index_input_dirs(), stage.required_file_patterns())

    def _report_post_stage(self, stage_name: str, stage: PipelineStage) -> None:
        """Index the folder the stage wrote and log its output report; never fails the stage (NTUI)."""
        output_dir = stage.output_dir()
        if not output_dir or not os.path.isdir(output_dir):
            return
        try:
            self._stage_indexer().index_post(stage_name, output_dir)
        except Exception as e:
            self.logger.warning(f"Output report after stage '{stage_name}' failed, stage kept as completed: {e}")

    def _run_stage(self, stage_name: str, completed_stages: list[str], partial_stages: list[str]) -> bool:
        """Check, validate, report and execute one registered stage; True on success."""
        if not self._check_dependencies(stage_name, completed_stages):
            return False
        stage = self.stages[stage_name]
        if not stage.validate():
            self.logger.error(f"Stage '{stage_name}' validation failed")
            return False
        self._report_pre_stage(stage_name, stage)
        with _stage_segment(stage_name):
            result = stage.execute()
        self._stage_exit_codes[stage_name] = result.return_code
        if result.partial:
            partial_stages.append(stage_name)
        if result.success:
            self._report_post_stage(stage_name, stage)
            return True
        if self.config.stop_on_error:
            self.logger.error("Stopping pipeline due to stage failure")
        return False

    def _run_tracked_stage(self, stage_name: str, completed_stages: list[str], partial_stages: list[str]) -> bool:
        """_run_stage bracketed by the stage's start and end rows in run_status.json, when the run has one."""
        if self.run_status is None:
            return self._run_stage(stage_name, completed_stages, partial_stages)
        self.run_status.stage_started(stage_name)
        with ProgressPoll(self.run_status, stage_name, self.stages[stage_name].output_dir()):
            succeeded = self._run_stage(stage_name, completed_stages, partial_stages)
        state = stage_state(succeeded, stage_name in partial_stages)
        self.run_status.stage_ended(stage_name, state, self._stage_exit_codes.get(stage_name))
        return succeeded

    def _log_summary(self, completed_stages: list[str], failed_stages: list[str], partial_stages: list[str]) -> int:
        """Log the execution summary and return the pipeline exit code."""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("Pipeline Execution Summary")
        self.logger.info("=" * 60)
        self.logger.info(f"Completed stages: {completed_stages}")
        if failed_stages:
            self.logger.info(f"Failed stages: {failed_stages}")
            self.logger.error("❌ Pipeline completed with errors")
            return 1
        if partial_stages:
            self.logger.warning(f"⚠️ Pipeline completed with partial stages: {partial_stages}")
            return PARTIAL_STATUS
        self.logger.info("✅ Pipeline completed successfully")
        return 0

    def run(self) -> int:
        """Run the pipeline."""
        self.logger.info("🚀 Starting Champollion Pipeline")
        self.logger.info(f"Root path: {self.config.root_path}")
        self.logger.info(f"Dataset: {self.config.dataset.name}")

        enabled_stages = self._get_enabled_stages()
        self.logger.info(f"Enabled stages: {enabled_stages}\n")
        if self.run_status is not None:
            self.run_status.open(self.config.outputs_path, enabled_stages)

        if not enabled_stages:
            self.logger.warning("No stages enabled. Nothing to do.")
            return 0

        completed_stages = []
        failed_stages = []
        partial_stages = []

        for stage_name in enabled_stages:
            raise_if_cancelled()
            if stage_name not in self.stages:
                self.logger.warning(f"Stage '{stage_name}' not registered. Skipping.")
                continue
            if self._run_tracked_stage(stage_name, completed_stages, partial_stages):
                completed_stages.append(stage_name)
                continue
            failed_stages.append(stage_name)
            if self.config.stop_on_error:
                break

        return self._log_summary(completed_stages, failed_stages, partial_stages)


def _compute_enabled_stages(config: PipelineConfig) -> list[str]:
    """The enabled stages in dependency order: a topological sort over config.dependencies, enabled ones only."""
    enabled = [name for name, is_enabled in config.stages.items() if is_enabled]
    sorted_stages: list[str] = []
    processed: set[str] = set()

    def add_stage_with_deps(stage_name: str) -> None:
        if stage_name in processed:
            return
        for dep in config.dependencies.get(stage_name, []):
            if dep in enabled:
                add_stage_with_deps(dep)
        if stage_name not in sorted_stages:
            sorted_stages.append(stage_name)
        processed.add(stage_name)

    for stage_name in enabled:
        add_stage_with_deps(stage_name)
    return sorted_stages


def _default_stage_indexer(config: PipelineConfig) -> StageIndexer:
    """The one place the sequential stages' indexer adapter is chosen."""
    return FileIndexStageIndexer(
        config.outputs_path,
        config.dataset.bids,
        config.dataset.path_to_graph or "",
        filters=graph_selection_filters(config.dataset),
        acquisition_selection=functools.partial(selected_acquisitions, config.dataset),
    )


# ====================== CLI Interface ======================


def create_default_config() -> PipelineConfig:
    """Create default configuration."""
    import champollion

    root_path = Path(PipelineConfig().root_path)
    config = PipelineConfig(
        root_path=str(root_path),
        data_path=str(root_path / "data"),
        outputs_path=str(root_path / "outputs"),
        champollion_v1_path=os.path.dirname(os.path.dirname(champollion.__file__)),
    )
    config.dataset.datasets_root = _compute_default_datasets_root(config)
    return config


def _compute_default_datasets_root(config: PipelineConfig) -> str:
    """The datasets_root of a default config: <data_path>/<dataset name>."""
    return str(Path(config.data_path) / config.dataset.name)


def _should_rederive_datasets_root(args: argparse.Namespace) -> bool:
    """True when the command line moves the default dataset folder without naming its root."""
    return args.datasets_root is None and (args.data_path is not None or args.dataset_name is not None)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    return ChampollionPipeline().parse_args()


def _profiling_session() -> ModuleType | None:
    """The profiling module of this process when a session is open, else None; never imports it."""
    return active_profiling()


def _start_config_profiling(config: PipelineConfig, args: argparse.Namespace) -> None:
    """Start profiling from config.profile_dir when neither --profile nor a parent already started it."""
    if args.profile is not None or not config.profile_dir or _profiling_session() is not None:
        return
    start_profiling(config.profile_dir, None, stage=SCRIPT_NAME)


def _stage_segment(stage_name: str) -> AbstractContextManager:
    """Profiling segment named after the stage when a session is open, else a no-op context."""
    session = _profiling_session()
    if session is None:
        return nullcontext()
    return session.profile_segment(stage_name)


def _apply_cli_overrides(config: PipelineConfig, args: argparse.Namespace, *, from_default: bool) -> None:
    """Apply command-line argument overrides to a PipelineConfig in place.

    ``from_default`` must be ``True`` when *config* was produced by
    :func:`create_default_config` (no ``--config`` file was supplied) and
    ``False`` when it was loaded from a YAML file.  The flag gates the
    REQ-DEFROOT dataset-root re-derivation that must only fire for the
    default config (REQ-DEFROOT-03/04).
    """
    fold_path_arguments(args)
    apply_config_arguments(config, args)
    if args.enable_all_stages:
        config.stages = dict.fromkeys(config.stages, True)
    if from_default and _should_rederive_datasets_root(args):
        # Default config only: re-derive the root for the new folder (REQ-DEFROOT-03); a --config YAML
        # datasets_root is never rewritten (REQ-DEFROOT-04), and an explicit --datasets-root wins.
        config.dataset.datasets_root = _compute_default_datasets_root(config)


def _save_config_template(args: argparse.Namespace) -> int:
    """Write the default configuration, with the command-line overrides, to --generate-config."""
    config = create_default_config()
    _apply_cli_overrides(config, args, from_default=True)
    check_input_kind_value(config.dataset)
    ConfigLoader.save_to_yaml(config, args.generate_config)
    logger.output(f"✅ Configuration template generated: {args.generate_config}")
    return 0


def _load_config(args: argparse.Namespace) -> PipelineConfig:
    """Load the --config YAML file, or the default configuration without one."""
    if args.config:
        logger.trace(f"Loading configuration from: {args.config}")
        return ConfigLoader.load_from_yaml(args.config)
    logger.trace("Using default configuration")
    return create_default_config()


def _build_streaming_settings(
    config: PipelineConfig, args: argparse.Namespace, run_log_path: str | None
) -> StreamingSettings:
    """StreamingSettings of this run from the overridden configuration."""
    return StreamingSettings(
        subjects_dir=_compute_morphologist_subjects_dir(config.dataset),
        output_dir=config.outputs_path,
        log_dir=StreamingSettings.compute_log_dir(config, run_log_path),
        n_workers=config.n_workers,
        worker_timeout=config.worker_timeout,
        dry_run=args.plan,
    )


def _resolve_streaming_input(config: PipelineConfig, args: argparse.Namespace) -> PipelineConfig:
    """Return config with the paths the input path fixes filled: the streaming subjects folder is the resolved one."""
    if config.dataset.morphologist_graphs or not config.dataset.input_path:
        return config
    configless_input = not args.config
    if configless_input:
        _apply_configless_dataset_root(config, args)
    kind = _apply_input_kind(config)
    if configless_input:
        # The streaming run writes the versioned embeddings folder itself and refuses a non-empty embeddings_path:
        # drop the inferred default, keep a value the command line gave.
        given_embeddings_path = config.dataset.embeddings_path
        config = _infer_configless_paths(config, kind, args)
        config.dataset.embeddings_path = given_embeddings_path
    return config


def _run_streaming_mode(
    config: PipelineConfig,
    args: argparse.Namespace,
    *,
    settle_run_files: Callable[[PipelineConfig], str | None],
    run_status: RunStatusFile | None = None,
) -> int:
    """Run the scan-centric streaming mode after its two guards; run_status, when given, is opened at run level.

    With --plan the run is the streaming dry run: the scans that would run are listed, none is processed, nothing is
    asked and no replay file or run_status.json is written. From the run_status.json write to the end of the run,
    SIGTERM or SIGINT cancels it (run_cancellable): the process tree is killed, the outputs of scans stopped mid-run are
    removed and the exit status is 128 + the signal number.
    """
    if not config.dataset.embeddings_only:
        logger.error(
            "--mode streaming requires dataset.embeddings_only: true in the --config YAML "
            "or the --embeddings-only argument (training aggregates subjects and must remain batch)."
        )
        return 1
    with _streaming_plan_guards(args.plan):
        config, picks, run_log_path = _prepare_streaming(config, args, run_status, settle_run_files)

        def _run_streaming() -> int:
            try:
                from champollion_pipeline.streaming.runner import run_parallel_pipeline
            except ImportError as e:
                logger.error(f"could not import champollion_pipeline.streaming.runner: {e}")
                return 1
            settings = _build_streaming_settings(config, args, run_log_path)
            models_path = _compute_models_source(config)
            if picks is None:
                return run_parallel_pipeline(settings, config.dataset, models_path)
            return run_parallel_pipeline(settings, config.dataset, models_path, acquisition_picks=picks)

        return run_cancellable(_run_streaming, run_status)


@contextmanager
def _streaming_plan_guards(plan: bool) -> Iterator[None]:
    """With --plan: no prompt, and the child processes' standard output goes to standard error; else nothing."""
    if not plan:
        yield
        return
    with prompts_off(), child_stdout_to_stderr():
        yield


def _prepare_streaming(
    config: PipelineConfig,
    args: argparse.Namespace,
    run_status: RunStatusFile | None,
    settle_run_files: Callable[[PipelineConfig], str | None],
) -> tuple[PipelineConfig, dict[str, list[str]] | None, str | None]:
    """The resolved streaming config, the --plan --auto acquisition picks (else None) and main.py's run log path.

    With --plan the undecided subject folders are logged and nothing is written; without it the replay file is
    written and run_status, when given, is opened.
    """
    config = _resolve_streaming_input(config, args)
    run_log_path = settle_run_files(config)
    if args.plan:
        choices = plan_streaming_acquisitions(config)
        log_streaming_choices(choices, auto=is_auto())
        log_streaming_models(config)
        return config, choices if is_auto() and choices else None, run_log_path
    ensure_dataset_input_record(config, args)
    write_replay_config(config)
    if run_status is not None:
        run_status.open(config.outputs_path, ())
    return config, None, run_log_path


def _apply_input_kind(config: PipelineConfig) -> InputKind | None:
    """Fill, in place, the fields the chosen kind of config.dataset.input_path fixes; return that kind.

    choose_input_kind decides the kind (None: input_path and input_kind empty, nothing changed); its
    InputChoiceError propagates.
    """
    kind = choose_input_kind(config.dataset)
    if kind is InputKind.T1:
        _apply_t1_input(config.dataset)
    elif kind is InputKind.MORPHOLOGIST:
        _apply_morphologist_input(config)
    return kind


def _apply_t1_input(dataset: DatasetConfig) -> None:
    """Stage 1 output root of a T1 input: the absolute input_path, when datasets_root is not set."""
    if not dataset.datasets_root:
        dataset.datasets_root = os.path.abspath(dataset.input_path)


def _apply_morphologist_input(config: PipelineConfig) -> None:
    """Subjects folder of a Morphologist input, when morphologist_graphs is not set, then the stage 1 skip.

    choose_subjects_folder asks or stops on several subjects folders; its InputChoiceError propagates.
    """
    dataset = config.dataset
    if not dataset.morphologist_graphs:
        folder = choose_subjects_folder(dataset)
        if folder is not None:
            dataset.morphologist_graphs = os.path.abspath(folder)
    _skip_morphologist_stage(config)


def _skip_morphologist_stage(config: PipelineConfig) -> None:
    """Disable stage 1 and log it once at INFO; a stage 1 already disabled stays silent."""
    if config.stages.get(_MORPHOLOGIST_STAGE):
        config.stages[_MORPHOLOGIST_STAGE] = False
        logger.info(f"Stage {_MORPHOLOGIST_STAGE} skipped: {config.dataset.input_path} holds Morphologist outputs")


def _apply_configless_dataset_root(config: PipelineConfig, args: argparse.Namespace) -> None:
    """Config-less input run, in place: no root given, the root is <data_path>/<dataset name>, named after the input.

    OUTPUT and --output-path are already folded into args.datasets_root (fold_path_arguments); a given root is kept.
    Without --outputs-path, outputs_path goes back to its empty default, so infer_paths puts it below the root.
    """
    if args.datasets_root is None:
        if args.dataset_name is None:
            config.dataset.name = Path(os.path.abspath(config.dataset.input_path)).name
        config.dataset.datasets_root = _compute_default_datasets_root(config)
        check_dataset_input(config.dataset.datasets_root, config.dataset.input_path)
    if args.outputs_path is None:
        config.outputs_path = PipelineConfig().outputs_path


def _prepare_configless_input_run(config: PipelineConfig, args: argparse.Namespace) -> None:
    """No --config, an input path: root from OUTPUT/--output-path/--datasets-root or <data_path>/<name>; all stages."""
    _apply_configless_dataset_root(config, args)
    if args.stages is None:
        config.stages = dict.fromkeys(config.stages, True)


def _infer_configless_paths(config: PipelineConfig, kind: InputKind, args: argparse.Namespace) -> PipelineConfig:
    """Config-less run: unset paths inferred below the run's dataset root, dataset named after that root."""
    config = infer_paths(config, config.dataset.input_path, kind)
    root = config.dataset.datasets_root
    if args.dataset_name is None and root:
        config.dataset.name = Path(os.path.abspath(root)).name
    return config


def _check_given_masks(config: PipelineConfig, args: argparse.Namespace) -> bool:
    """Refuse --region-masks beside --masks-version, let --masks-version clear a Config file map, check the map.

    Runs in both modes, before any stage and any resolver call. Raises ArgumentConflictError naming both options, or
    RegionMasksError naming the faulty value (one ERROR record, exit 2, in run()). Returns True when --masks-version
    cleared a non-empty Config file map (the sequential branch then logs one INFO record naming the override).
    """
    if args.region_masks is not None and args.masks_version is not None:
        raise ArgumentConflictError(
            f"{REGION_MASKS_OPTION} cannot be given together with --masks-version: the map names the Mask version "
            "of each region model name; drop one of them"
        )
    is_map_dropped = False
    if args.masks_version is not None:
        is_map_dropped = bool(config.dataset.region_masks)
        config.dataset.region_masks = []
    parse_given_region_masks(config.dataset.region_masks)
    return is_map_dropped


def _resolve_run_masks(config: PipelineConfig, args: argparse.Namespace) -> RunMasks:
    """The run's RunMasks: a Mask version is given by --masks-version or a Config file masks_version without a map.

    A Config file region_masks list that is empty (the replay of a --masks run) is no map. The stage 4 models source
    is computed on every sequential run, a given map run included, so its "Stage 4 models source" line is logged here
    and again by stage 4 (accepted). resolve_run_masks' RegionMasksError (a mixed given map on Hugging Face, a partial
    local model set) reaches run(): one ERROR record, exit 2, before the replay file is written.
    """
    dataset = config.dataset
    keys = ConfigLoader.read_dataset_keys(args.config) if args.config else frozenset()
    is_version_given = args.masks_version is not None or ("masks_version" in keys and not dataset.region_masks)
    models_source = _compute_models_source(config) or None
    return resolve_run_masks(dataset, is_version_given=is_version_given, models_source=models_source)


def _check_run_masks(config: PipelineConfig, run_masks: RunMasks) -> tuple[str, ...]:
    """Check the run's Mask versions against the local model set; log one WARNING record per accepted mismatch.

    MaskVersionStop (no single Mask version given none, or a mismatch without dataset.allow_version_mismatch) reaches
    run(): one ERROR record, exit 2, before the replay file and any stage. Returns the WARNING texts logged.
    """
    names = compute_run_region_names(run_masks.source, config.dataset.regions) if run_masks.source else ()
    texts = check_run_masks(run_masks, run_names=names, allow_mismatch=config.dataset.allow_version_mismatch)
    for text in texts:
        logger.warning(text)
    return texts


class _AcceptedMismatchFilter(logging.Filter):
    """Drops stage 4's accepted-mismatch WARNING records: main.py already logged one per region model name."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.levelno == logging.WARNING and _STAGE4_ACCEPTED_TEXT in record.getMessage())


@contextmanager
def _silence_stage4_mismatch(active: bool) -> Iterator[None]:
    """While active, stage 4's "running anyway (--allow-version-mismatch)" WARNING records are dropped; else nothing.

    Scoped to the orchestrator run of a run whose accepted mismatches main.py logged before stage 1.
    """
    if not active:
        yield
        return
    stage4_loggers = [logging.getLogger(name) for name in _STAGE4_CHECKS_LOGGERS]
    record_filter = _AcceptedMismatchFilter()
    for stage4_logger in stage4_loggers:
        stage4_logger.addFilter(record_filter)
    try:
        yield
    finally:
        for stage4_logger in stage4_loggers:
            stage4_logger.removeFilter(record_filter)


def _apply_run_masks(config: PipelineConfig, run_masks: RunMasks, *, inferred: bool) -> None:
    """Set the run's map and label on config.dataset; re-key the inferred version paths when the label changed."""
    dataset = config.dataset
    dataset.region_masks = format_region_masks(run_masks.region_masks) if run_masks.region_masks else []
    previous = dataset.masks_version
    dataset.masks_version = run_masks.label
    if inferred and run_masks.label != previous:
        refresh_version_paths(config, previous)


def _run_pipeline(
    args: argparse.Namespace,
    settle_run_files: Callable[[PipelineConfig], str | None],
    run_status: RunStatusFile | None,
) -> int:
    """The --generate-config template, or the configured run in streaming or batch mode.

    The --env file and the process environment are read first, so their refusals come before any output; their
    values go over the --config YAML (or the default config) of a run and under its command-line arguments, never
    into the template.
    """
    env_values = read_env_values(args.env)
    if args.generate_config:
        return _save_config_template(args)
    config = _load_config(args)
    apply_env_values(config, env_values)
    _apply_cli_overrides(config, args, from_default=not args.config)
    settle_removed_config_keys(config, args)
    check_input_kind_value(config.dataset)
    check_graph_selection_filters(config.dataset)
    is_map_dropped = _check_given_masks(config, args)
    if not args.plan:
        _start_config_profiling(config, args)
    if config.mode == "streaming":
        return _run_streaming_mode(config, args, settle_run_files=settle_run_files, run_status=run_status)
    if args.plan:
        return _print_plan(config, args, is_map_dropped, settle_run_files)
    config, _kind, accepted = _resolve_batch_config(config, args, is_map_dropped)
    settle_run_files(config)
    choose_scans(config)
    choose_graphs(config)
    write_replay_config(config)
    ensure_dataset_input_record(config, args)
    with _silence_stage4_mismatch(bool(accepted)):
        orchestrator = PipelineOrchestrator(config)
        orchestrator.run_status = run_status
        return run_cancellable(orchestrator.run, run_status)


def _resolve_batch_config(
    config: PipelineConfig, args: argparse.Namespace, is_map_dropped: bool
) -> tuple[PipelineConfig, InputKind | None, tuple[str, ...]]:
    """The batch run configuration, its input kind and the accepted Mask version mismatch texts; writes nothing."""
    configless_input = not args.config and bool(config.dataset.input_path)
    if configless_input:
        _prepare_configless_input_run(config, args)
    kind = _apply_input_kind(config)
    if configless_input:
        config = _infer_configless_paths(config, kind, args)
    if is_map_dropped:
        logger.info(
            f"--masks-version {args.masks_version} given: the per-region Mask version map of the Config file "
            f"{args.config} is dropped"
        )
    run_masks = _resolve_run_masks(config, args)
    accepted = _check_run_masks(config, run_masks)
    _apply_run_masks(config, run_masks, inferred=configless_input)
    return config, kind, accepted


def _print_plan(
    config: PipelineConfig,
    args: argparse.Namespace,
    is_map_dropped: bool,
    settle_run_files: Callable[[PipelineConfig], str | None],
) -> int:
    """--plan: resolve the batch run configuration with no prompt, print its plan as JSON on standard output, 0.

    Every record and write of the resolution goes to standard error; no stage, replay file or run log is written.
    """
    with prompts_off(), planning_stdout() as stdout:
        config, kind, _accepted = _resolve_batch_config(config, args, is_map_dropped)
        settle_run_files(config)
        plan = build_plan(config, kind, _compute_enabled_stages(config), PipelineOrchestrator.STAGE_REGISTRY)
    write_plan(plan, stdout)
    return 0


def main() -> int:
    """Main entry point for the pipeline."""
    init_pipeline_process()
    return ChampollionPipeline(run_pipeline=_run_pipeline, check_updates=check_for_updates).main()


if __name__ == "__main__":
    sys.exit(main())
