"""Shared helpers of the main.py stage tests.

The orchestrator of main.py lives in src/champollion_pipeline/cli.py (TASK-CLICMD-BDRABCZUK-0FD3652CD077;
main.py is a thin shim). Each test module loads cli.py by file path under its own private module name,
so module-level patches stay private to that test module. The stage helpers replace the script class in its
own module by a MagicMock, run the stage and return the argv handed to ``parse_args``.
"""

import dataclasses
import importlib.util
import logging
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from champollion_pipeline.utils.input_kind import InputKind, detect_input_kind

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_PY = REPO_ROOT / "src" / "champollion_pipeline" / "cli.py"


def load_main_module(module_name):
    """Load the orchestrator module cli.py under the private name ``module_name``."""
    spec = importlib.util.spec_from_file_location(module_name, CLI_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def option_values(argv, option):
    """Values given to ``option`` in argv, in either the '--opt=V' or the '--opt V' form."""
    values = []
    for i, token in enumerate(argv):
        if token == option:
            values.append(argv[i + 1] if i + 1 < len(argv) else None)
        elif token.startswith(option + "="):
            values.append(token.split("=", 1)[1])
    return values


def stage_paths_config(main_module):
    """PipelineConfig with every path the six stages read set to a distinct value."""
    config = main_module.PipelineConfig(models_path="/models", outputs_path="/outputs")
    dataset = config.dataset
    dataset.input_path = "/raw"  # noqa: V101
    dataset.morphologist_graphs = "/graphs"  # noqa: V101
    dataset.cortical_tiles_output = "/tiles"  # noqa: V101
    dataset.crops_path = "/crops"  # noqa: V101
    dataset.datasets_root = "/data/MYDATASET"  # noqa: V101
    dataset.snapshots_path = "/snapshots"  # noqa: V101
    return config


def tiles_config(main_module):
    """PipelineConfig with the paths RunCorticalTilesStage reads set to distinct values."""
    config = main_module.PipelineConfig()
    config.dataset.morphologist_graphs = "/graphs"  # noqa: V101
    config.dataset.cortical_tiles_output = "/tiles"  # noqa: V101
    return config


def masks_version_config(main_module, masks_version, hf_enabled):
    """PipelineConfig with the given masks_version and the requested model source."""
    config = main_module.PipelineConfig(models_path="/models", outputs_path="/outputs")
    dataset = config.dataset
    dataset.datasets_root = "/data/MYDATASET"  # noqa: V101
    dataset.masks_version = masks_version  # noqa: V101
    dataset.hf_enabled = hf_enabled  # noqa: V101
    if hf_enabled:
        dataset.hf_repo_id = "neurospin/Champollion_V1"  # noqa: V101
    return config


def capture_stage_argv(stage_cls, script_path, stage_name, config, logger_name):
    """Run ``stage_cls.execute()`` with the class at ``script_path`` mocked; return the argv it built."""
    script_cls = MagicMock()
    script_cls.return_value.run.return_value = 0
    with patch(script_path, script_cls):
        stage = stage_cls(stage_name, config, logging.getLogger(logger_name))
        result = stage.execute()
    assert result.success, result.message
    script_cls.return_value.parse_args.assert_called_once()
    return list(script_cls.return_value.parse_args.call_args[0][0])


def tiles_stage_argv(main_module, config, logger_name):
    """Argv RunCorticalTilesStage builds, with RunCorticalTiles mocked."""
    return capture_stage_argv(
        main_module.RunCorticalTilesStage,
        "champollion_pipeline.run_cortical_tiles.RunCorticalTiles",
        "run_cortical_tiles",
        config,
        logger_name,
    )


def embeddings_stage_argv(main_module, config, stage_name, logger_name):
    """Argv GenerateEmbeddingsStage builds, with GenerateEmbeddings mocked."""
    return capture_stage_argv(
        main_module.GenerateEmbeddingsStage,
        "champollion_pipeline.generate_embeddings.GenerateEmbeddings",
        stage_name,
        config,
        logger_name,
    )


def stub_main_setup(module, monkeypatch):
    """Stub the update check and the process setup of a loaded main module and of ScriptBuilder; return module."""
    monkeypatch.setattr(module, "check_for_updates", lambda: None)
    monkeypatch.setattr(module, "init_pipeline_process", lambda: logging.getLogger())
    monkeypatch.setattr("champollion_utils.script_builder.init_process", lambda *a, **k: logging.getLogger())
    monkeypatch.setattr("champollion_utils.script_builder.check_for_updates", lambda *a, **k: None)
    return module


def stub_script_entry_point(monkeypatch, module, script_class, argv):
    """Prepare an in-process run of a script entry point; return the list each run() call is appended to.

    ``script_class.run`` becomes a stub returning 0; the update check, the process-wide logging setup of
    ScriptBuilder and the module's own ``init_pipeline_process`` / ``detach_frozen_root_handlers`` (when it
    has them) become no-ops; ``sys.argv`` becomes ``argv``. Used by the --log tests of the console scripts
    and of the src/ scripts.
    """
    calls = []

    def _fake_run(self):
        calls.append(self)
        return 0

    monkeypatch.setattr(script_class, "run", _fake_run)
    monkeypatch.setattr("champollion_utils.script_builder.check_for_updates", lambda *a, **k: None)
    monkeypatch.setattr("champollion_utils.script_builder.init_process", lambda *a, **k: None)
    for setup_name in ("init_pipeline_process", "detach_frozen_root_handlers"):
        if hasattr(module, setup_name):
            monkeypatch.setattr(module, setup_name, lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", list(argv))
    return calls


def record_logged_before_run(caplog, level, prefix):
    """(run, seen): run() appends to seen whether a caplog record at level starting with prefix was logged."""
    seen: list[bool] = []

    def run(*_args, **_kwargs) -> int:
        seen.append(
            any(record.levelno == level and record.getMessage().startswith(prefix) for record in caplog.records)
        )
        return 0

    return run, seen


def enter_work_dir(monkeypatch, tmp_path):
    """Create tmp_path/cwd, make it the working directory for the test, and return it."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    return cwd


def enter_clean_work_dir(monkeypatch, tmp_path):
    """enter_work_dir with HF_TOKEN and the CHAMPOLLION_* variables of the process environment removed."""
    for name in list(os.environ):
        if name == "HF_TOKEN" or name.startswith("CHAMPOLLION_"):
            monkeypatch.delenv(name)
    return enter_work_dir(monkeypatch, tmp_path)


def fake_script(argv, name, on_run=None):
    """Script class mock recording the argv of ``name`` in ``argv``; ``on_run`` gets that argv when it runs."""
    script_cls = MagicMock()
    script = script_cls.return_value

    def parse_args(args) -> None:
        argv[name] = list(args)

    def run(*_args, **_kwargs) -> int:
        if on_run is not None:
            on_run(argv[name])
        return 0

    script.parse_args.side_effect = parse_args  # noqa: V101
    script.run.side_effect = run  # noqa: V101
    return script_cls


@dataclasses.dataclass
class RunOutcome:
    """Exit status of one main() run and the PipelineConfigs it handed to the orchestrator."""

    status: int | str | None
    configs: list


def main_runner(main_module, monkeypatch, before_run=None):
    """Return a function running main_module.main() with the given arguments.

    The orchestrator is replaced by a recorder and the update check, process setup and profiling are
    switched off; the function returns the exit status and the configurations main() handed over.
    ``before_run`` is called with the arguments before each run.
    """
    configs: list = []

    class _RecordingOrchestrator:
        STAGE_REGISTRY = main_module.PipelineOrchestrator.STAGE_REGISTRY

        def __init__(self, config) -> None:
            configs.append(config)

        def run(self) -> int:
            return 0

    monkeypatch.setattr(main_module, "check_for_updates", lambda: None)
    monkeypatch.setattr(main_module, "init_pipeline_process", lambda: logging.getLogger())
    monkeypatch.setattr(main_module, "start_profiling", lambda *a, **k: None)
    monkeypatch.setattr(main_module, "PipelineOrchestrator", _RecordingOrchestrator)
    monkeypatch.setattr("champollion_utils.script_builder.check_for_updates", lambda *a, **k: None)
    monkeypatch.setattr("champollion_utils.script_builder.init_process", lambda *a, **k: logging.getLogger())
    monkeypatch.setattr("champollion_utils.script_builder.start_profiling", lambda *a, **k: None)

    def _run(*cli_args: str) -> RunOutcome:
        if before_run is not None:
            before_run(cli_args)
        configs.clear()
        monkeypatch.setattr("sys.argv", ["main.py", *cli_args])
        try:
            status = main_module.main()
        except SystemExit as stop:
            status = stop.code
        return RunOutcome(status=status, configs=list(configs))

    return _run


def ran_config(outcome: RunOutcome, cli_args: tuple[str, ...]):
    """The one configuration main() ran; fails when main() refused the command line or ran none."""
    assert outcome.status == 0, f"main() exit status {outcome.status} for {list(cli_args)}, expected 0"
    assert len(outcome.configs) == 1, f"main() ran {len(outcome.configs)} configurations for {list(cli_args)}"
    return outcome.configs[0]


GRAPH_FOLDER = ("t1mri", "default_acquisition", "default_analysis", "folds", "3.1")
STAGE1_SUBJECTS = ("derivatives", "morphologist-6.0")


def make_t1_input(tmp_path, name="t1set"):
    """Folder ``name`` under tmp_path holding one top-level T1 file; return it."""
    raw = tmp_path / name
    raw.mkdir()
    (raw / "sub-01.nii.gz").write_bytes(b"synthetic")
    assert detect_input_kind(str(raw)) is InputKind.T1
    return raw


def make_morphologist_input(tmp_path, name="morphset", with_t1=False):
    """Dataset root ``name`` holding the left and right graphs of one subject under derivatives/morphologist-6.0.

    With ``with_t1`` it also holds a top-level T1 file, so the input kind is both and the kind prompt asks.
    """
    root = tmp_path / name
    graphs = root.joinpath(*STAGE1_SUBJECTS, "sub-01", *GRAPH_FOLDER)
    graphs.mkdir(parents=True)
    for side in ("L", "R"):
        (graphs / f"{side}sub-01.arg").write_text("synthetic")
    if with_t1:
        (root / "sub-01.nii.gz").write_bytes(b"synthetic")
    assert detect_input_kind(str(root)) is (InputKind.BOTH if with_t1 else InputKind.MORPHOLOGIST)
    return root


def mocked_stage_argv(harness, monkeypatch, tmp_path, stage_script, *args: str, configure=None) -> list[str]:
    """Run main() with one stage only and its script class mocked; return the command line of that stage.

    ``harness`` is the tests.main_input_autodetect_harness module, passed in by the caller because it imports this
    module. ``stage_script`` is (stage name, dotted path of its script class). main.py is loaded in tmp_path/cwd by
    the harness, on a batch terminal, with a Morphologist input; ``configure`` gets the PipelineConfig and tmp_path
    before the run. Shared by the --auto stage tests.
    """
    stage, script_path = stage_script
    main_module = harness._main_module_under_test(monkeypatch, tmp_path)
    harness._batch(monkeypatch)
    config = harness._stop_config(main_module, tmp_path, make_morphologist_input(tmp_path))
    if configure is not None:
        configure(config, tmp_path)
    argv: dict[str, list[str]] = {}
    with patch(script_path, fake_script(argv, stage)):
        status = harness._exit_status(main_module, monkeypatch, config, "--stages", stage, *args)
    assert stage in argv, f"{stage} did not run (exit status {status})"
    return argv[stage]
