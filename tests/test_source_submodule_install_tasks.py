"""Source developers keep the submodule install tasks (TASK-CONDA-BDRABCZUK-9B0C436CD368).

Denis Riviere, origin/conda_cp b908cf3 (2026-12-18): the install and test rules from the submodule sources
stay for source developers after the pipeline becomes a conda package. These tests guard that the merge
keeps them.

Requirement ids are in each test's docstring. Offline: reads ``pixi.toml``; no pixi call, no network.
"""

import shlex
from pathlib import Path

import pytest
import tomllib

pytestmark = pytest.mark.unit  # noqa: V107

ROOT = Path(__file__).resolve().parent.parent
PIXI_TOML = ROOT / "pixi.toml"


def _task_definitions(name: str) -> list[dict]:
    """Every definition of task ``name`` in [tasks] and [feature.*.tasks], as {"cmd", "depends-on"} tables."""
    pixi = tomllib.loads(PIXI_TOML.read_text(encoding="utf-8"))
    tables = [pixi.get("tasks", {})] + [feature.get("tasks", {}) for feature in pixi.get("feature", {}).values()]
    found = []
    for table in tables:
        if name in table:
            task = table[name]
            found.append({"cmd": task} if isinstance(task, str) else task)
    return found


def _pip_editable_targets(cmd: str) -> list[str]:
    """Paths given to ``pip install -e`` in a shell command, resolved against a leading ``cd <dir> &&``."""
    targets, cwd = [], ""
    for segment in cmd.split("&&"):
        words = shlex.split(segment)
        if words[:1] == ["cd"] and len(words) == 2:
            cwd = words[1] if not cwd else f"{cwd}/{words[1]}"
        if "pip" in words and "install" in words and "-e" in words:
            target = words[words.index("-e") + 1]
            targets.append(str(Path(cwd, target)) if cwd else str(Path(target)))
    return targets


def test_install_cortical_tiles_installs_submodule_editable():
    """REQ-CONDA-BDRABCZUK-421637C1F68F."""
    definitions = _task_definitions("install-cortical-tiles")
    assert definitions, "pixi.toml declares no install-cortical-tiles task"

    for task in definitions:
        assert "external/cortical_tiles" in _pip_editable_targets(task.get("cmd", "")), task


def test_install_champollion_runs_init_submodules_then_installs_editable():
    """REQ-CONDA-BDRABCZUK-618DA0B5AAB1."""
    definitions = _task_definitions("install-champollion")
    assert definitions, "pixi.toml declares no install-champollion task"

    for task in definitions:
        assert "init-submodules" in task.get("depends-on", []), task
        assert "external/champollion_V1" in _pip_editable_targets(task.get("cmd", "")), task
