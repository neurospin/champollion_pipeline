"""The champollion-pipeline script class: parser, parse-time refusals, run-log spool and refusal-to-status mapping.

champollion_pipeline.cli binds ChampollionPipeline and injects its run body (_run_pipeline) and its update check
(check_for_updates) from cli.main(); built with no argument, the class parses and refuses as the command line does.
"""

import argparse
import logging
import os
import sys
import tempfile
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext, suppress
from datetime import datetime

from champollion_utils.script_builder import ScriptBuilder
from champollion_utils.update_check import check_for_updates

from champollion_pipeline import replay_config
from champollion_pipeline.cli_options import ArgumentConflictError, add_config_arguments, add_path_arguments
from champollion_pipeline.config import GraphSelectionFilterError, PipelineConfig
from champollion_pipeline.derivatives_layout import DERIVATIVES_DIRNAME, compute_run_log_path
from champollion_pipeline.env_file import EnvFileError, add_env_argument
from champollion_pipeline.flag_aliases import strip_removed_option
from champollion_pipeline.generate_morphologist_graphs import (
    REMOVED_SULCAL_RECOGNITION_MESSAGE,
    REMOVED_SULCAL_RECOGNITION_OPTION,
)
from champollion_pipeline.input_kind_choice import InputChoiceError, auto_choices
from champollion_pipeline.mask_version_checks import MaskVersionStop
from champollion_pipeline.option_description import add_describe_option, exit_if_describe_asked
from champollion_pipeline.plan_mode import DRY_RUN_REMOVED_TEXT, add_plan_option, is_dry_run_given, planning_stdout
from champollion_pipeline.run_masks import RegionMasksError
from champollion_pipeline.run_status import RunStatusFile

logger = logging.getLogger("champollion_pipeline.main")

# Exit status of a command-line usage error, as argparse uses.
_USAGE_ERROR_STATUS = 2
REMOVED_HULL_OPTION = "--path-sk-with-hull"
REMOVED_HULL_OPTION_TEXT = (
    "--path-sk-with-hull is removed and ignored: champollion-pipeline no longer reads a skeleton-with-hull folder."
)
# Help text of --auto.
AUTO_HELP = (
    "At each choice the run would otherwise ask at a prompt or stop on, take the first candidate in sorted read "
    "order and log the pick; a choice an option, a --scan-choices line or the config file decides stays decided"
)

SCRIPT_NAME = "champollion_pipeline"
SCRIPT_DESCRIPTION = "Champollion Pipeline Orchestrator"
_HELP_EPILOG = """
Examples:
  # Run with default config
  python main.py

  # Run with custom config
  python main.py --config configs/my_experiment.yaml

  # Run specific stages
  python main.py --stages generate_embeddings

  # Enable all stages
  python main.py --enable-all-stages

  # Generate template config
  python main.py --generate-config my_config.yaml
        """


class RunLogRootMissing(ValueError):
    """A bare --log in a run with an empty dataset.datasets_root: its run log has no folder (exit status 2)."""


_RUN_LOG_ROOT_MISSING_TEXT = (
    "a bare --log writes the run log under the datasets root, and this run has none: give --log <PATH>, "
    "or a datasets root (OUTPUT, --datasets-root or dataset.datasets_root)"
)

# The run body cli injects: (parsed arguments, run-file settler, run_status.json writer or None) -> exit status.
RunPipeline = Callable[[argparse.Namespace, Callable[[PipelineConfig], str | None], RunStatusFile | None], int]


class ChampollionPipeline(ScriptBuilder):
    """main.py as a ScriptBuilder script: the shared run log, profiling and process setup."""

    def __init__(
        self, *, run_pipeline: RunPipeline | None = None, check_updates: Callable[[], object] | None = None
    ) -> None:
        self._run_pipeline = run_pipeline
        self._check_updates = check_updates
        self._spool_path: str | None = None
        self._run_started_at: datetime | None = None
        self._run_root = ""
        self._run_status: RunStatusFile | None = None
        super().__init__(SCRIPT_NAME, SCRIPT_DESCRIPTION)
        self._add_pipeline_options()

    def _create_parser(self) -> argparse.ArgumentParser:  # noqa: V105 - ScriptBuilder hook
        """Keep main.py's raw help layout and its examples epilog."""
        return argparse.ArgumentParser(
            prog=self.script_name,
            description=self.description,
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=_HELP_EPILOG,
            allow_abbrev=False,
        )

    def _add_log_option(self) -> None:  # noqa: V105 - ScriptBuilder hook
        """Add nothing: main.py's --log takes a DIR (or none), and _add_pipeline_options adds it in place."""

    def _add_pipeline_options(self) -> None:
        """Add the orchestrator options, then one option per config field from the registry."""
        self.parser.add_argument("--config", type=str, help="Path to configuration YAML file")
        self.parser.add_argument("--enable-all-stages", action="store_true", help="Enable all pipeline stages")
        self.parser.add_argument(
            "--generate-config", type=str, metavar="OUTPUT_PATH", help="Generate a template configuration file and exit"
        )
        add_describe_option(self.parser)
        add_plan_option(self.parser)
        self.parser.add_argument("--auto", action="store_true", help=AUTO_HELP)
        add_config_arguments(self.parser)
        add_path_arguments(self.parser)
        add_env_argument(self.parser)

    def _resolve_log_path(self) -> str | None:  # noqa: V105 - ScriptBuilder hook
        """main.py's own run log: only with a bare --log and no --plan, a spool in the temporary directory first.

        _settle_run_files moves it to default_log_path() once the datasets root is known. args.log is left as is.
        """
        if self.args.log != "" or self.args.plan:
            return None
        self._run_started_at = datetime.now().astimezone()
        fd, self._spool_path = tempfile.mkstemp(prefix=f"{SCRIPT_NAME}_spool_", suffix=".log")
        os.close(fd)
        return self._spool_path

    def default_log_path(self) -> str:
        """<datasets_root>/derivatives/.log/champollion_pipeline_<YYYYmmdd-HHMMSS>.log, stamped with the start time."""
        return compute_run_log_path(
            os.path.join(self._run_root, DERIVATIVES_DIRNAME), SCRIPT_NAME, self._run_started_at
        )

    def _settle_run_files(self, config: PipelineConfig) -> str | None:
        """Refuse a run with no run-log or logs folder, then move the spool to the run log; its path, else None.

        Called once per run, --plan included, before any scan-choice prompt, run file or stage. A failed move logs one
        WARNING and the run goes on without a kept run log.
        """
        if self.args.log == "" and not config.dataset.datasets_root:
            raise RunLogRootMissing(_RUN_LOG_ROOT_MISSING_TEXT)
        replay_config.logs_folder(config)
        if self.args.plan or self._spool_path is None:
            return None
        self._run_root = os.path.abspath(config.dataset.datasets_root)
        path = self.default_log_path()
        try:
            self.run_log_capture.move_to(path)
        except OSError as error:
            logger.warning("Run log not moved to %s: %s; it is not kept", path, error)
        return path

    def _discard_spool(self) -> None:
        """Remove the run-log spool when it is still there (a moved spool is already gone)."""
        if self._spool_path is None:
            return
        with suppress(FileNotFoundError):
            os.unlink(self._spool_path)

    def main(self) -> int:
        """ScriptBuilder.main, then the run-log spool removed whatever the outcome."""
        try:
            return super().main()
        finally:
            self._discard_spool()

    def parse_args(self, args: list[str] | None = None) -> argparse.Namespace:
        """Refuse --dry-run, --enable-sulcal-recognition (one ERROR each, exit 2); else describe options or parse.

        --path-sk-with-hull and its value are dropped first, with one WARNING: the option is removed and ignored.
        """
        argv, is_hull_given = strip_removed_option(sys.argv[1:] if args is None else args, (REMOVED_HULL_OPTION,))
        if is_hull_given:
            logger.warning(REMOVED_HULL_OPTION_TEXT)
        removed = any(arg.split("=", 1)[0] == REMOVED_SULCAL_RECOGNITION_OPTION for arg in argv)
        if is_dry_run_given(argv):
            logger.error(DRY_RUN_REMOVED_TEXT)
        if removed:
            logger.error(REMOVED_SULCAL_RECOGNITION_MESSAGE)
        if removed or is_dry_run_given(argv):
            self.parser.exit(_USAGE_ERROR_STATUS)
        exit_if_describe_asked(self.parser, argv)
        return super().parse_args(argv)

    def build(self) -> "ChampollionPipeline":
        """Parse the arguments, then check for updates once, never with --generate-config or --plan.

        With --plan, --profile and --profile-mode are dropped: ScriptBuilder.main then starts no profiling. The update
        check is the injected one, else this module's check_for_updates.
        """
        self.parse_args()
        if self.args.plan:
            self.args.profile = None
            self.args.profile_mode = None  # noqa: V101 - read by ScriptBuilder.main
        if not self.args.generate_config and not self.args.plan:
            (self._check_updates or check_for_updates)()
        return self

    def print_args(self) -> "ChampollionPipeline":
        """Log the parsed arguments at debug level only: the console shows no raw argument dict."""
        shown = {
            key: value
            for key, value in vars(self.args).items()
            if not (key in ("log", "profile", "profile_mode") and value is None)
        }
        logger.debug("%s arguments: %s", self.script_name, shown)
        return self

    def run(self) -> int:
        """Run the pipeline; InputChoiceError (its exit_status: 1; NeitherInput, its subclass DerivedVolumesOnly and
        LooseGraphInput 2), ArgumentConflictError, EnvFileError, RegionMasksError, MaskVersionStop,
        GraphSelectionFilterError (2): one ERROR record. With --plan, standard output carries
        only the plan: every other write goes to standard error. The run_status.json file, when the run opened one,
        ends with the exit status of the process. A sequential run cancelled by SIGTERM or SIGINT returns 128 + the
        signal number (run_cancel.py wrote the file's end); KeyboardInterrupt and other BaseException outside the
        stage loop leave the file as it is."""
        self._run_status = RunStatusFile(sys.argv)
        try:
            exit_status = self._exit_status()
        except SystemExit as error:
            self._run_status.finish(_system_exit_status(error.code))
            raise
        except Exception:
            self._run_status.finish(1)
            raise
        self._run_status.finish(exit_status)
        return exit_status

    def _exit_status(self) -> int:
        """The exit status of the injected run body, its expected refusals mapped to their exit statuses."""
        try:
            with planning_stdout() if self.args.plan else nullcontext(), _auto_mode(self.args):
                return self._run_pipeline(self.args, self._settle_run_files, self._run_status)
        except InputChoiceError as error:
            logger.error(str(error))
            return error.exit_status
        except (
            ArgumentConflictError,
            EnvFileError,
            RegionMasksError,
            MaskVersionStop,
            GraphSelectionFilterError,
            RunLogRootMissing,
            replay_config.LogsFolderMissing,
        ) as error:
            logger.error(str(error))
            return _USAGE_ERROR_STATUS


def _system_exit_status(code: object) -> int:
    """The process exit status of a SystemExit code, as Python sets it: None 0, an int itself, anything else 1."""
    if code is None:
        return 0
    return code if isinstance(code, int) else 1


def _auto_mode(args: argparse.Namespace) -> AbstractContextManager[None]:
    """auto_choices() with --auto, else a context that changes nothing."""
    return auto_choices() if args.auto else nullcontext()
