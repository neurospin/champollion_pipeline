"""A stage 2 pipeline_loop_2mm.json of a 1.0.0 run, reused in place, holding path_to_skeleton_with_hull.

TASK-HULLDROP-BDRABCZUK-B017A142A143. USER DECISION 2026-12-21 21:46 (overrides the exit 2 of 21:22): such a file
follows the rule of an old --config file (tests/test_hulldrop_old_config.py). Given --allow-removed-keys, one WARNING,
the key and its value left in the file, cortical_tiles runs. Not given, the key is removed from the file (a backup of
the file kept beside it, one WARNING naming the key, the file and the backup) and cortical_tiles runs.
champollion-cortical-tiles asks nothing (red's reading: a stage script follows the flag). champollion-pipeline hands
the flag to stage 2 as it hands --allow-version-mismatch to stage 4. Requirement ids are given in each test's
docstring. USER DECISION 2026-12-22 11:55: the backup is <file name>.<YYYYmmdd-HHMMSS>.bak and overwrites no file.
"""

import json
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from champollion_pipeline.run_cortical_tiles import RunCorticalTiles
from champollion_pipeline.streaming import stages as streaming_stages
from tests.hulldrop_backups import backup_stamp, changed_files, take_backup_names
from tests.main_input_autodetect_harness import (
    MORPHOLOGIST_6,
    STAGE2,
    _batch,
    _main_module_under_test,
    _run_stages,
    _stop_config,
    _t1_dataset,
)
from tests.main_run_recorders import in_mode
from tests.stage2_layout import GRAPH_DIR, stage_dirs_on_template
from tests.streaming_fixtures import make_dataset, make_settings

pytestmark = pytest.mark.unit  # noqa: V107

FLAG = "--allow-removed-keys"
FIELD = "allow_removed_keys"
CROP_CONFIG_KEY = "path_to_skeleton_with_hull"
OLD_VALUE = "t1mri/default_acquisition/default_analysis/segmentation"


def _messages(pipeline_caplog, level: int) -> list[str]:
    return [record.getMessage() for record in pipeline_caplog.records if record.levelno == level]


def _backups(config_path: Path, original: bytes) -> list[Path]:
    """Files beside ``config_path``, other than it, holding ``original``: its bytes before the run."""
    return [
        path
        for path in sorted(config_path.parent.iterdir())
        if path.is_file() and path != config_path and path.read_bytes() == original
    ]


def _stale_run(
    tmp_path: Path, *extra: str, prepare: Callable[[Path], None] | None = None
) -> tuple[int | str | None, int, Path, bytes]:
    """champollion-cortical-tiles on an output folder holding a 1.0.0 pipeline_loop_2mm.json, given ``extra``.

    ``prepare``, when given, gets the path of that file before the run.

    Returns (exit status: run()'s return value or the SystemExit code, cortical_tiles commands run, that file, its
    bytes before the run).
    The command line holds no --path-sk-with-hull: parsing it must succeed (REQ-HULLDROP-BDRABCZUK-1634E4D9FCF9).
    """
    input_dir, output_dir, config_path = stage_dirs_on_template(tmp_path, {CROP_CONFIG_KEY: OLD_VALUE})
    original = config_path.read_bytes()
    if prepare is not None:
        prepare(config_path)
    script = RunCorticalTiles()
    try:
        script.parse_args([str(input_dir), str(output_dir), "--path-to-graph", GRAPH_DIR, *extra])
    except SystemExit as stop:
        pytest.fail(f"champollion-cortical-tiles refused the command line {list(extra)} (exit status {stop.code})")
    with (
        patch.object(script, "validate_paths", return_value=True),
        patch.object(script, "execute_command", return_value=0) as execute,
    ):
        try:
            status = script.run()
        except SystemExit as stop:
            status = stop.code
    return status, execute.call_count, config_path, original


# ====================== champollion-cortical-tiles ======================


def test_no_flag_runs_cortical_tiles(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-91D3963D7846 (root 2607071CD820)."""
    status, commands, config_path, _original = _stale_run(tmp_path)
    assert commands > 0, f"no cortical_tiles command run on {config_path} (exit status {status})"
    assert status == 0, f"exit status {status}, expected 0"


def test_no_flag_removes_key(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-C4A4FC9283D8."""
    status, _commands, config_path, _original = _stale_run(tmp_path)
    held = json.loads(config_path.read_text())
    assert CROP_CONFIG_KEY not in held, f"{config_path} still holds {CROP_CONFIG_KEY} (exit status {status})"


def test_removal_keeps_a_backup_beside_the_file(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-E1BA0234DF86."""
    status, _commands, config_path, original = _stale_run(tmp_path)
    assert CROP_CONFIG_KEY not in json.loads(config_path.read_text()), f"key not removed (exit status {status})"
    backups = _backups(config_path, original)
    assert len(backups) == 1, f"{len(backups)} files beside {config_path} hold its bytes before the run: {backups}"


def test_removal_logs_one_warning_naming_key_file_and_backup(tmp_path, pipeline_caplog):
    """REQ-HULLDROP-BDRABCZUK-CEB4A58A0F7B (root DC96A9A27F3F)."""
    _status, _commands, config_path, original = _stale_run(tmp_path)
    warnings = [message for message in _messages(pipeline_caplog, logging.WARNING) if CROP_CONFIG_KEY in message]
    assert len(warnings) == 1, f"{len(warnings)} WARNING records naming {CROP_CONFIG_KEY}, expected 1: {warnings}"
    backups = _backups(config_path, original)
    assert backups, f"no backup of {config_path} beside it"
    for text in (str(config_path), str(backups[0])):
        assert text in warnings[0], f"{text!r} not in the WARNING record: {warnings[0]}"


def test_flag_logs_one_warning_naming_key_and_file(tmp_path, pipeline_caplog):
    """REQ-HULLDROP-BDRABCZUK-6E3EEAB0DE5C."""
    _status, _commands, config_path, _original = _stale_run(tmp_path, FLAG)
    warnings = [message for message in _messages(pipeline_caplog, logging.WARNING) if CROP_CONFIG_KEY in message]
    assert len(warnings) == 1, f"{len(warnings)} WARNING records naming {CROP_CONFIG_KEY}, expected 1: {warnings}"
    assert str(config_path) in warnings[0], f"the WARNING record does not name {config_path}: {warnings[0]}"


def test_flag_runs_cortical_tiles(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-CF7630311F0E."""
    status, commands, config_path, _original = _stale_run(tmp_path, FLAG)
    assert commands > 0, f"{FLAG}: no cortical_tiles command run on {config_path} (exit status {status})"
    assert status == 0, f"{FLAG}: exit status {status}, expected 0"


def test_flag_keeps_the_key_value(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-5DC8CFC9A090."""
    status, _commands, config_path, _original = _stale_run(tmp_path, FLAG)
    held = json.loads(config_path.read_text())
    assert held.get(CROP_CONFIG_KEY) == OLD_VALUE, (
        f"{FLAG}: {CROP_CONFIG_KEY} of {config_path} is {held.get(CROP_CONFIG_KEY)!r}, expected {OLD_VALUE!r} "
        f"(exit status {status})"
    )


def test_backup_name_is_file_name_time_stamp_bak(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-4AE4F1CC46EF: <file name>.<YYYYmmdd-HHMMSS>.bak, the local time of the removal."""
    start = datetime.now().replace(microsecond=0)
    status, _commands, config_path, original = _stale_run(tmp_path)
    end = datetime.now()
    backups = _backups(config_path, original)
    assert len(backups) == 1, f"{len(backups)} backups of {config_path} (exit status {status}): {backups}"
    stamp = backup_stamp(config_path, backups[0])
    assert stamp is not None, f"backup name {backups[0].name!r} is not {config_path.name}.<YYYYmmdd-HHMMSS>.bak"
    assert start <= stamp <= end, f"backup time stamp {stamp} outside the run ({start} to {end})"


def test_removal_overwrites_no_existing_file(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-2FF87DC24081: the backup names of the seconds around the run are taken beforehand."""
    taken: dict[Path, bytes] = {}
    status, _commands, config_path, original = _stale_run(
        tmp_path, prepare=lambda path: taken.update(take_backup_names(path))
    )
    assert CROP_CONFIG_KEY not in json.loads(config_path.read_text()), f"key not removed (exit status {status})"
    changed = changed_files(taken)
    assert not changed, f"files beside {config_path} overwritten or removed by the run: {changed}"
    backups = _backups(config_path, original)
    assert len(backups) == 1, f"{len(backups)} backups of {config_path} beside it: {backups}"


# ====================== The flag handed to stage 2 ======================


def _sequential_stage2_argv(monkeypatch, tmp_path: Path, *args: str) -> list[str]:
    """Stage 2 arguments of a sequential main.py run of a T1 input given ``args``, the stage scripts mocked.

    --datasets-root names the Dataset root on the command line: a config-less input run would otherwise infer it
    from the input, away from the subjects folder made below.
    """
    module = _main_module_under_test(monkeypatch, tmp_path)
    config = in_mode(_stop_config(module, tmp_path, _t1_dataset(tmp_path)), "sequential")
    root = config.dataset.datasets_root
    # The subjects folder stage 1 would write: stage 2 checks it exists before any stage runs.
    Path(root, *MORPHOLOGIST_6).mkdir(parents=True)
    _batch(monkeypatch)
    status, argv = _run_stages(module, monkeypatch, config, "--datasets-root", root, *args)
    if STAGE2 not in argv:
        pytest.fail(f"{list(args)}: stage 2 did not run (exit status {status}, stages run {sorted(argv)})")
    return argv[STAGE2]


def test_sequential_stage2_args_carry_the_flag(monkeypatch, tmp_path):
    """REQ-HULLDROP-BDRABCZUK-D2A7CA5D0C2C: main.py run with stages 1 and 2, their scripts mocked."""
    stage2_argv = _sequential_stage2_argv(monkeypatch, tmp_path, FLAG)
    assert FLAG in stage2_argv, f"stage 2 arguments hold no {FLAG}: {stage2_argv}"


def test_streaming_stage2_args_carry_the_flag(tmp_path):
    """REQ-HULLDROP-BDRABCZUK-3B52AB85E34A: dataset.allow_removed_keys mirrors dataset.allow_version_mismatch."""
    subjects = tmp_path / "subjects"
    subjects.mkdir()
    dataset = make_dataset(tmp_path, path_to_graph="t1mri/default_acquisition/default_analysis/folds/3.3/base")
    setattr(dataset, FIELD, True)
    argv = streaming_stages._cortical_tiles_argv("in", "out", make_settings(tmp_path, subjects), dataset)
    assert FLAG in [arg.split("=", 1)[0] for arg in argv], f"streaming stage 2 arguments hold no {FLAG}: {argv}"
