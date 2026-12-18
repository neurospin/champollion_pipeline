#!/usr/bin/env python3
"""
Stage 2 hands cortical_tiles the sulcal-regions JSON as an explicit argument (TASK-CONDA-BDRABCZUK-4712D4A23584).

cortical_tiles (dev a3287ec, conda route) no longer resolves a '$local' brain_regions_json itself: it takes the value
of its --brain_regions_json argument and raises a ValueError naming that flag without one. The pipeline ships
resources/sulci_regions_champollion_V1.json in its package and passes that file's absolute path on each crop
command line, whatever the working directory.

- REQ-CONDA-BDRABCZUK-866AFBA98C1B: each generate_sulcal_regions command line that RunCorticalTiles builds carries
  --brain_regions_json followed by the absolute path of resources/sulci_regions_champollion_V1.json inside the
  directory of the imported champollion_pipeline package.
"""

from pathlib import Path

import pytest

from champollion_pipeline import run_cortical_tiles
from champollion_pipeline.utils.cortical_tiles_config import CropPass
from tests.stage2_layout import (  # noqa: F401
    _stub_whole_brain_functions,  # noqa: V103 - autouse fixture
    parsed_script,
    run_mocked,
    stage_dirs_on_template,
)

pytestmark = pytest.mark.unit  # noqa: V107

OPTION = "--brain_regions_json"
# The package directory, read from the module under test (champollion_pipeline/run_cortical_tiles.py).
PACKAGED_TABLE = Path(run_cortical_tiles.__file__).resolve().parent / "resources" / "sulci_regions_champollion_V1.json"
SCRIPT_PATH = "/opt/cortical_tiles/brainvisa/generate_sulcal_regions.py"
# Since REQ-CONDA-BDRABCZUK-DB64FEF313D2, stage 2 runs the crop as ``python -m <module>``.
CROP_MODULE = "cortical_tiles.brainvisa.generate_sulcal_regions"


def _is_crop_launcher(token):
    """``token`` names the crop step: the module (``-m`` form) or a generate_sulcal_regions.py script path."""
    token = str(token)
    return token == CROP_MODULE or token.endswith("generate_sulcal_regions.py")


def _assert_carries_packaged_table(cmd):
    """``cmd`` holds --brain_regions_json once, followed by the absolute path of the packaged regions JSON."""
    cmd = [str(token) for token in cmd]
    assert OPTION in cmd, f"{OPTION} not on the crop command line: {cmd}"
    assert cmd.count(OPTION) == 1, cmd
    value = cmd[cmd.index(OPTION) + 1]
    assert Path(value).is_absolute(), f"{OPTION} value is not absolute: {value!r}"
    assert Path(value).resolve() == PACKAGED_TABLE, f"{OPTION} {value!r} is not {PACKAGED_TABLE}"


def test_run_command_carries_packaged_brain_regions_json(tmp_path):
    """REQ-CONDA-BDRABCZUK-866AFBA98C1B: the run's crop command (-r regions) carries the packaged regions JSON."""
    input_dir, output_dir, _ = stage_dirs_on_template(tmp_path)
    script = parsed_script(input_dir, output_dir, "--njobs", "1")
    cmd = script._build_crop_command(SCRIPT_PATH, "", regions=["S.C.-sylv."])
    _assert_carries_packaged_table(cmd)


def test_crop_pass_command_carries_packaged_brain_regions_json(tmp_path):
    """REQ-CONDA-BDRABCZUK-866AFBA98C1B: a crop pass's command (one side, one Mask version) carries it too."""
    input_dir, output_dir, _ = stage_dirs_on_template(tmp_path)
    script = parsed_script(input_dir, output_dir, "--njobs", "1")
    crop_pass = CropPass(version="canonical_25", side="L", regions=("S.C.-sylv.",))
    cmd = script._build_crop_command(SCRIPT_PATH, "", crop_pass)
    _assert_carries_packaged_table(cmd)


def test_run_from_another_cwd_passes_packaged_brain_regions_json(tmp_path, monkeypatch):
    """REQ-CONDA-BDRABCZUK-866AFBA98C1B: run() started outside the source tree launches the crop with the packaged
    regions JSON (the path does not depend on the working directory)."""
    input_dir, output_dir, _ = stage_dirs_on_template(tmp_path / "data")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    script = parsed_script(input_dir, output_dir, "--njobs", "1")
    crop_calls = [
        call.args[0]
        for call in run_mocked(script).call_args_list
        if any(_is_crop_launcher(token) for token in call.args[0])
    ]
    assert crop_calls, "generate_sulcal_regions was never launched"
    for cmd in crop_calls:
        _assert_carries_packaged_table(cmd)
