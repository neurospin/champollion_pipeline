#!/usr/bin/env python3
"""
--log from the console entry points of the stage scripts (RUNLOG epic, TASK-RUNLOG-BDRABCZUK-3FC46A6918C4).

champollion_utils ScriptBuilder (>= 0.3.0) owns --log [PATH]: ScriptBuilder.main() wraps print_args,
before_run and run in a RunLogCapture. The module-level main() of a stage script is the console entry
point declared in pyproject.toml's [project.scripts] (and what ``python -m`` runs); it must go through
ScriptBuilder.main() for --log to write anything.

Each test calls the entry point in-process with sys.argv patched. The script class's run() is replaced
by a stub returning 0, so no stage work runs; the update check and the process-wide logging setup
(init_pipeline_process, init_process) are replaced by no-ops so the root logger and sys.excepthook of
the test session stay untouched. The bare --log case replaces default_log_path() by a temporary path:
the stage-specific paths themselves are covered by test_stage_default_log_path.py and
test_maintenance_default_log_path.py.
"""

import importlib
import inspect
from os.path import join
from pathlib import Path

import pytest
import tomllib
from champollion_utils.script_builder import ScriptBuilder

from tests.main_stage_helpers import stub_script_entry_point

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"

ROOT = "/data/myproject"
DERIVATIVES = join(ROOT, "derivatives")
MASK_VERSION_DIR = join(DERIVATIVES, "champollion_V1", "canonical_26")
HF_REPO = "neurospin/Champollion_V1"

# Smallest command line each console script parses (without --log); nothing is read from these paths.
ENTRY_POINT_ARGV = {
    "champollion-morphologist": ["/raw/t1", ROOT],
    "champollion-cortical-tiles": [
        join(DERIVATIVES, "morphologist-6.0", "subjects"),
        DERIVATIVES,
        "--path_to_graph=t1mri/default_acquisition/default_analysis/folds/3.3/base",
        "--path_sk_with_hull=t1mri/default_acquisition/default_analysis/segmentation/mesh",
    ],
    "champollion-config": [
        join(DERIVATIVES, "cortical_tiles-2026", "crops", "canonical_26", "2mm"),
        "--dataset=myproject",
        "--masks=canonical_26",
    ],
    "champollion-embeddings": [HF_REPO, ROOT, "--masks=canonical_26"],
    "champollion-combine": [
        join(MASK_VERSION_DIR, "region_embeddings"),
        f"--output_path={join(MASK_VERSION_DIR, 'combined')}",
    ],
    "champollion-snapshots": [
        f"--output_dir={join(MASK_VERSION_DIR, 'snapshots')}",
        f"--embeddings_dir={join(MASK_VERSION_DIR, 'embeddings')}",
    ],
    "champollion-train": ["--dataset=myproject", "--region=cingulate_left"],
    "champollion-prune": [DERIVATIVES, "--qc=/data/myproject/qc.tsv"],
    "champollion-purge": [DERIVATIVES, "--subject=sub-123456"],
    "champollion-pipeline": [],
    "champollion-labelling-qc": [
        join(DERIVATIVES, "morphologist-6.0", "subjects"),
        join(ROOT, "qc", "labelling_qc.tsv"),
        "--path_to_graph=t1mri/default_acquisition/default_analysis/folds/3.3",
    ],
}


def _console_scripts() -> dict[str, str]:
    """Return the [project.scripts] table of pyproject.toml: entry-point name -> "module:function"."""
    with PYPROJECT.open("rb") as handle:
        return tomllib.load(handle)["project"]["scripts"]


CONSOLE_SCRIPTS = sorted(_console_scripts())
# champollion-pipeline keeps the --log=DIR folder meaning of main.py (REQ-RUNLOG-BDRABCZUK-29718A5CDD2D).
LOG_DIR_SCRIPTS = ("champollion-pipeline",)
LOG_PATH_SCRIPTS = [name for name in CONSOLE_SCRIPTS if name not in LOG_DIR_SCRIPTS]
# champollion-pipeline moves the run log of a bare --log to default_log_path() in run(), once the PipelineConfig is
# resolved and before any stage (user decision D4 2026-12-17, TASK-LOGDEFAULT-BDRABCZUK-74919FDD8DF4): its stub run()
# settles the run files of a config whose datasets_root lies below tmp_path, as the real run() does.
SETTLING_SCRIPTS = ("champollion-pipeline",)


def test_every_console_script_has_a_command_line():
    """The parametrized tests below cover each declared console script."""
    assert set(CONSOLE_SCRIPTS) == set(ENTRY_POINT_ARGV)


def _entry_point_and_script_class(name: str):
    """Import the console script's module; return its entry-point function and its ScriptBuilder subclass."""
    module_name, function_name = _console_scripts()[name].split(":")
    module = importlib.import_module(module_name)
    # Bound, not defined: champollion_pipeline.cli imports its class (REQ 763B head 6A31).
    classes = list(
        {
            id(obj): obj
            for _, obj in inspect.getmembers(module, inspect.isclass)
            if issubclass(obj, ScriptBuilder) and obj is not ScriptBuilder
        }.values()
    )
    assert len(classes) == 1, f"{module_name} binds {classes!r}, expected one ScriptBuilder subclass"
    return module, getattr(module, function_name), classes[0]


def _stub_run_settling_run_files(monkeypatch, module, script_class, calls: list, datasets_root: Path) -> None:
    """run() stub recording the call, then settling the run files of a config with ``datasets_root``; returns 0."""

    def _run(self) -> int:
        calls.append(self)
        config = module.create_default_config()
        config.dataset.datasets_root = str(datasets_root)  # noqa: V101
        self._settle_run_files(config)
        return 0

    monkeypatch.setattr(script_class, "run", _run)


@pytest.fixture
def stubbed_entry_point(monkeypatch, tmp_path):
    """Return a function (name, log_arg) -> (exit code, run calls) running the entry point with run() stubbed.

    A SETTLING_SCRIPTS run() stub also settles the run files, its datasets_root tmp_path/dataset.
    """

    def _run(name: str, log_arg: str):
        module, entry_point, script_class = _entry_point_and_script_class(name)
        calls = stub_script_entry_point(monkeypatch, module, script_class, [name, *ENTRY_POINT_ARGV[name], log_arg])
        if name in SETTLING_SCRIPTS:
            _stub_run_settling_run_files(monkeypatch, module, script_class, calls, tmp_path / "dataset")
        return entry_point(), calls

    return _run


# REQ-RUNLOG-BDRABCZUK-29718A5CDD2D (revises REQ-RUNLOG-BDRABCZUK-79BCF456CFC5)
@pytest.mark.parametrize("name", LOG_PATH_SCRIPTS)
def test_console_script_log_path_writes_run_log(tmp_path, stubbed_entry_point, name):
    log_path = tmp_path / "explicit" / f"{name}.log"
    exit_code, calls = stubbed_entry_point(name, f"--log={log_path}")
    assert exit_code == 0
    assert len(calls) == 1
    assert log_path.is_file(), f"{name} --log={log_path} wrote no run log"


# REQ-RUNLOG-BDRABCZUK-51FEBBE2CBB2
@pytest.mark.parametrize("name", CONSOLE_SCRIPTS)
def test_console_script_bare_log_writes_at_default_log_path(tmp_path, monkeypatch, stubbed_entry_point, name):
    log_path = tmp_path / "default" / f"{name}.log"
    _, _, script_class = _entry_point_and_script_class(name)
    monkeypatch.setattr(script_class, "default_log_path", lambda self: str(log_path))
    exit_code, calls = stubbed_entry_point(name, "--log")
    assert exit_code == 0
    assert len(calls) == 1
    assert log_path.is_file(), f"{name} --log wrote no run log at default_log_path() {log_path}"
