"""Stage code finds cortical_tiles and champollion_V1 as installed modules (TASK-CONDA-BDRABCZUK-9B0C436CD368).

After the merge of origin/conda_cp a conda install has no external/ source tree: stage 2 runs
``python -m cortical_tiles.brainvisa.generate_sulcal_regions`` and the default champollion_v1_path is the
installation of the importable ``champollion`` package.

Requirement ids are in each test's docstring. Offline: execute_command is mocked; the installed champollion
is a stand-in module in sys.modules whose __file__ lies outside the repository.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from champollion_pipeline.cli import create_default_config
from tests.stage2_layout import crop_command_script, run_to_crop_command

pytestmark = pytest.mark.unit  # noqa: V107

GENERATE_SULCAL_REGIONS_MODULE = "cortical_tiles.brainvisa.generate_sulcal_regions"
REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_MODULE = "champollion_pipeline.train_champollion"


def test_crop_command_runs_generate_sulcal_regions_module(tmp_path):
    """REQ-CONDA-BDRABCZUK-DB64FEF313D2."""
    script = crop_command_script(tmp_path)

    _, mock_exec = run_to_crop_command(script, return_value=1)

    assert mock_exec.call_count == 1
    cmd = mock_exec.call_args.args[0]
    assert cmd[:3] == [sys.executable, "-m", GENERATE_SULCAL_REGIONS_MODULE], f"crop command starts {cmd[:3]}"


def test_default_champollion_v1_path_is_installed_distribution_root(tmp_path, monkeypatch):
    """REQ-CONDA-BDRABCZUK-A7FB5529A624: a champollion installed outside the repository (a conda site-packages)."""
    package_dir = tmp_path / "site-packages" / "champollion"
    package_dir.mkdir(parents=True)
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    installed = types.ModuleType("champollion")
    vars(installed).update(__file__=str(package_dir / "__init__.py"))
    monkeypatch.setitem(sys.modules, "champollion", installed)

    config = create_default_config()

    assert Path(config.champollion_v1_path).resolve() == package_dir.parent.resolve()


def _python(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter that imports champollion_pipeline from this checkout's src/."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT / "src"), env.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO_ROOT, env=env, timeout=300
    )


def test_train_module_imports_without_champollion():
    """REQ-CONDA-BDRABCZUK-8AF80C7C743C: the cortical-tiles environment has no champollion_V1 install."""
    # A None entry in sys.modules makes `import champollion` raise ImportError, as in an environment without it.
    result = _python(f"import sys; sys.modules['champollion'] = None; import {TRAIN_MODULE}")

    assert result.returncode == 0, f"importing {TRAIN_MODULE} without champollion failed:\n{result.stderr[-2000:]}"


def test_train_module_import_leaves_champollion_unimported():
    """REQ-CONDA-BDRABCZUK-75F82484DF99: importing the module does not import champollion."""
    result = _python(
        f"import sys, {TRAIN_MODULE}; print(sorted(m for m in sys.modules if m.split('.')[0] == 'champollion'))"
    )

    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == "[]", f"importing {TRAIN_MODULE} imported {result.stdout.strip()}"
