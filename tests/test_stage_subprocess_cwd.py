"""Stage 1-2 subprocesses get cwd= and the process cwd never moves (TASK-PYTHONIC-BDRABCZUK-FEA9D87B8576).

User decision 2026-10-30: no chdir at all (no context-manager helper, no contextlib.chdir);
generate_morphologist_graphs and run_cortical_tiles pass the working directory of their
subprocess through ScriptBuilder.execute_command(cmd, shell, cwd), available from
champollion_utils 0.4.0. Reading the cwd (the LOG line of REQ-LOGGING-BDRABCZUK-205E7A01F3F1)
stays allowed.

REQ-PYTHONIC-BDRABCZUK-F7EE03ADDB6A, -E4EF4855A4EA: neither module source calls a function named chdir.
REQ-PYTHONIC-BDRABCZUK-AD5613FEB639: morphologist-cli runs with the input directory as cwd.
REQ-PYTHONIC-BDRABCZUK-41A36519D15F (revised 2026-12-18, origin/conda_cp): the generate_sulcal_regions crop command
runs in the working directory of the stage 2 process (no script-directory cwd: cortical_tiles is an installed module).
REQ-PYTHONIC-BDRABCZUK-83D824016E94, -ECF42A00512C: run() leaves the process cwd as found, on return and on raise.
The champollion-utils pin of pyproject.toml (REQ-PYTHONIC-BDRABCZUK-4D443088B18B, REQ-DEPS-BDRABCZUK-3CDB8C323174)
is superseded: pyproject.toml declares no champollion-utils dependency (tests/test_conda_package_metadata.py).
"""

import ast
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from champollion_pipeline.generate_morphologist_graphs import GenerateMorphologistGraphs
from tests.stage2_layout import crop_command_script, run_to_crop_command

pytestmark = pytest.mark.unit  # noqa: V107

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGE_DIR = _REPO_ROOT / "src" / "champollion_pipeline"


class _SubprocessFailure(RuntimeError):
    """Stand-in for an exception escaping execute_command."""


def _chdir_calls(module: str) -> list[int]:
    """Line numbers of every call whose callee is named chdir (chdir(...), os.chdir(...), contextlib.chdir(...))."""
    tree = ast.parse((_PACKAGE_DIR / f"{module}.py").read_text(encoding="utf-8"))
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        if name == "chdir":
            lines.append(node.lineno)
    return lines


@pytest.mark.parametrize("module", ["generate_morphologist_graphs", "run_cortical_tiles"])
def test_source_has_no_chdir_call(module):
    """REQ-PYTHONIC-BDRABCZUK-F7EE03ADDB6A (generate_morphologist_graphs), -E4EF4855A4EA (run_cortical_tiles)."""
    assert _chdir_calls(module) == [], f"{module}.py calls chdir at line(s) {_chdir_calls(module)}"


@pytest.fixture
def launch_dir(tmp_path, monkeypatch):
    """A process cwd distinct from every stage directory; the test starts there."""
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.chdir(launch)
    return launch


def _morphologist(tmp_path: Path) -> GenerateMorphologistGraphs:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    script = GenerateMorphologistGraphs()
    script.parse_args([str(input_dir), str(output_dir)])
    return script


def _run_morphologist(script: GenerateMorphologistGraphs, **execute_command):
    with (
        patch.object(script, "_run_input_qc", return_value=["sub-01.nii.gz"]),
        patch.object(script, "execute_command", **execute_command) as mock_exec,
    ):
        return script.run(), mock_exec


def test_morphologist_cli_receives_input_directory_as_cwd(tmp_path, launch_dir):
    """REQ-PYTHONIC-BDRABCZUK-AD5613FEB639."""
    script = _morphologist(tmp_path)

    _, mock_exec = _run_morphologist(script, return_value=0)

    assert mock_exec.call_count == 1
    assert mock_exec.call_args.args[0][0] == "morphologist-cli"
    assert mock_exec.call_args.kwargs.get("cwd") == script.args.input


def test_generate_sulcal_regions_runs_in_stage_working_directory(tmp_path, launch_dir):
    """REQ-PYTHONIC-BDRABCZUK-41A36519D15F: no cwd, or the stage 2 process's own working directory."""
    script = crop_command_script(tmp_path)

    result, mock_exec = run_to_crop_command(script, return_value=1)

    assert result == 1
    assert mock_exec.call_count == 1
    assert any("generate_sulcal_regions" in str(part) for part in mock_exec.call_args.args[0])
    assert mock_exec.call_args.kwargs.get("cwd") in (None, str(launch_dir)), mock_exec.call_args.kwargs


def test_morphologist_run_keeps_process_cwd_when_execute_command_raises(tmp_path, launch_dir):
    """REQ-PYTHONIC-BDRABCZUK-83D824016E94, raise path."""
    script = _morphologist(tmp_path)

    with pytest.raises(_SubprocessFailure):
        _run_morphologist(script, side_effect=_SubprocessFailure("morphologist-cli crashed"))

    assert os.getcwd() == str(launch_dir)


def test_morphologist_run_keeps_process_cwd_on_return(tmp_path, launch_dir):
    """REQ-PYTHONIC-BDRABCZUK-83D824016E94, return path."""
    script = _morphologist(tmp_path)

    result, _ = _run_morphologist(script, return_value=0)

    assert result == 0
    assert os.getcwd() == str(launch_dir)


def test_cortical_tiles_run_keeps_process_cwd_when_execute_command_raises(tmp_path, launch_dir):
    """REQ-PYTHONIC-BDRABCZUK-ECF42A00512C, raise path."""
    script = crop_command_script(tmp_path)

    with pytest.raises(_SubprocessFailure):
        run_to_crop_command(script, side_effect=_SubprocessFailure("generate_sulcal_regions crashed"))

    assert os.getcwd() == str(launch_dir)


def test_cortical_tiles_run_keeps_process_cwd_on_return(tmp_path, launch_dir):
    """REQ-PYTHONIC-BDRABCZUK-ECF42A00512C, return path."""
    script = crop_command_script(tmp_path)

    result, _ = run_to_crop_command(script, return_value=1)

    assert result == 1
    assert os.getcwd() == str(launch_dir)
