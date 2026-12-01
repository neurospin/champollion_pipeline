#!/usr/bin/env python3
"""
champollion-pipeline --describe-options: the JSON description of every command-line option, for a GUI form.

The expected options come from the parser champollion-pipeline parses its command line with
(ChampollionPipeline().parser) at test time, never from a hand-written list: an option added to the parser
later is expected in the description without an edit here.

Requirements: REQ-GUI-BDRABCZUK-21EF9F995E25 (a command builder reads the options from champollion-pipeline),
REQ-GUI-BDRABCZUK-DA79DC4073CF (one entry per parser argument),
REQ-GUI-BDRABCZUK-1F74F94F416A (entries in parser order),
REQ-GUI-BDRABCZUK-5FB9179677F1 (entry mirrors the parser argument),
REQ-GUI-BDRABCZUK-7FF36222D586 (config_field; supersedes REQ-GUI-BDRABCZUK-BDB5BB63ED9C),
REQ-GUI-BDRABCZUK-E68C12D7BA1A (kind of a config field argument),
REQ-GUI-BDRABCZUK-D286460E73C0 (kind of any other argument),
REQ-GUI-BDRABCZUK-2F9604E909E5 (schema_version),
REQ-GUI-BDRABCZUK-FF9393044194 (stages and default dependencies),
REQ-GUI-BDRABCZUK-BA96C69BC070 (input kinds),
REQ-GUI-BDRABCZUK-625545E05181 (exit status 0),
REQ-GUI-BDRABCZUK-BC1ACDBFE5CE (no stage),
REQ-GUI-BDRABCZUK-D37D6562F516 (no update check),
REQ-GUI-BDRABCZUK-2EACA8B0DE64 (nothing from the --env file),
REQ-GUI-BDRABCZUK-501D21FC5BE6 (nothing from the process environment).
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from champollion_pipeline import cli
from champollion_pipeline.cli_options import CONFIG_ARGUMENTS, PATH_ALIASES
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.input_kind_choice import INPUT_KINDS

REPO_ROOT = Path(__file__).resolve().parent.parent
DESCRIBE_OPTION = "--describe-options"
DEPENDENCIES_VARIABLE = "CHAMPOLLION_DEPENDENCIES"
# A valid stage dependencies object that differs from the default one: generate_snapshots depends on nothing.
CHANGED_DEPENDENCIES = '{"generate_snapshots": []}'
CHANGED_STAGE = "generate_snapshots"
SUBPROCESS_TIMEOUT = 300

# Entry key -> attribute of the argparse Action the entry describes.
ENTRY_ATTRIBUTES = (
    ("flags", "option_strings"),
    ("dest", "dest"),
    ("metavar", "metavar"),
    ("nargs", "nargs"),
    ("choices", "choices"),
    ("default", "default"),
    ("help", "help"),
)


@pytest.fixture(autouse=True)  # noqa: V103 - autouse
def side_effects(monkeypatch, tmp_path):
    """Record the update checks and the stage runs main() would make; process setup is a no-op; cwd is tmp_path."""
    calls: dict[str, list] = {"update_check": [], "orchestrator": [], "streaming": []}

    def _record_update(*args, **kwargs):
        calls["update_check"].append((args, kwargs))

    def _record_orchestrator(*args, **kwargs):
        calls["orchestrator"].append((args, kwargs))
        raise AssertionError("PipelineOrchestrator built under --describe-options")

    def _record_streaming(*args, **kwargs):
        calls["streaming"].append((args, kwargs))
        raise AssertionError("streaming run started under --describe-options")

    monkeypatch.setattr(cli, "check_for_updates", _record_update, raising=False)
    monkeypatch.setattr("champollion_utils.script_builder.check_for_updates", _record_update)
    monkeypatch.setattr(cli, "PipelineOrchestrator", _record_orchestrator)
    monkeypatch.setattr(cli, "_run_streaming_mode", _record_streaming)
    monkeypatch.setattr(cli, "init_pipeline_process", lambda *a, **k: None)
    monkeypatch.setattr("champollion_utils.script_builder.init_process", lambda *a, **k: None)
    monkeypatch.delenv(DEPENDENCIES_VARIABLE, raising=False)
    monkeypatch.chdir(tmp_path)
    return calls


def _run_main(monkeypatch, capsys, *args: str) -> tuple[int, str, str]:
    """Exit status, stdout and stderr of champollion-pipeline's main() run in process with args."""
    monkeypatch.setattr(sys, "argv", ["champollion-pipeline", *args])
    try:
        status = cli.main()
    except SystemExit as stop:
        status = stop.code
    captured = capsys.readouterr()
    return (0 if status is None else status), captured.out, captured.err


def _describe(monkeypatch, capsys, *args: str) -> dict:
    """The JSON object --describe-options prints, with any extra args; fails when the exit status is not 0."""
    status, out, err = _run_main(monkeypatch, capsys, DESCRIBE_OPTION, *args)
    assert status == 0, f"exit status {status}; stderr: {err}"
    return json.loads(out)


def _described_actions() -> list[argparse.Action]:
    """The arguments of champollion-pipeline's own parser, other than --help and --describe-options."""
    parser = cli.ChampollionPipeline().parser
    return [
        action
        for action in parser._actions
        if not isinstance(action, argparse._HelpAction) and DESCRIBE_OPTION not in action.option_strings
    ]


def _key(flags, dest) -> tuple:
    return (tuple(flags), dest)


def _entries_by_key(description: dict) -> dict[tuple, dict]:
    return {_key(entry["flags"], entry["dest"]): entry for entry in description["options"]}


def _as_json(value):
    """value as it reads back from JSON: tuples become lists."""
    return json.loads(json.dumps(value))


def _field_rows_by_dest() -> dict:
    """Registry row of the config field each argument dest sets, the PATH_ALIASES forms included."""
    rows = {row.dest: row for row in CONFIG_ARGUMENTS}
    by_field = {row.field_name: row for row in CONFIG_ARGUMENTS}
    for alias in PATH_ALIASES:
        for _name, dest in alias.forms:
            rows[dest] = by_field[alias.field_name]
    return rows


def _config_field_name(row) -> str:
    return f"{'dataset' if row.is_dataset_field else 'pipeline'}.{row.field_name}"


def test_python_main_py_describe_options_prints_json_and_exits_0(tmp_path):
    """REQ-GUI-BDRABCZUK-21EF9F995E25: python main.py --describe-options gives name, values, default, help."""
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "main.py"), DESCRIBE_OPTION],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=SUBPROCESS_TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    description = json.loads(result.stdout)
    described_flags = {flag for entry in description["options"] for flag in entry["flags"]}
    expected_flags = {flag for action in _described_actions() for flag in action.option_strings}
    assert expected_flags <= described_flags, sorted(expected_flags - described_flags)
    for entry in description["options"]:
        assert {"flags", "choices", "default", "help"} <= set(entry), entry


def test_options_hold_one_entry_per_parser_argument(monkeypatch, capsys):
    """REQ-GUI-BDRABCZUK-DA79DC4073CF: one entry per parser argument, none for --help or --describe-options."""
    description = _describe(monkeypatch, capsys)
    described = Counter(_key(entry["flags"], entry["dest"]) for entry in description["options"])
    expected = Counter(_key(action.option_strings, action.dest) for action in _described_actions())
    assert described == expected


def test_options_follow_parser_order(monkeypatch, capsys):
    """REQ-GUI-BDRABCZUK-1F74F94F416A: the entries follow the order of the arguments in the parser (--help order)."""
    described = [_key(entry["flags"], entry["dest"]) for entry in _describe(monkeypatch, capsys)["options"]]
    expected = [_key(action.option_strings, action.dest) for action in _described_actions()]
    assert described == expected


@pytest.mark.parametrize(("entry_key", "attribute"), ENTRY_ATTRIBUTES, ids=[key for key, _ in ENTRY_ATTRIBUTES])
def test_option_entry_mirrors_parser_argument(monkeypatch, capsys, entry_key, attribute):
    """REQ-GUI-BDRABCZUK-5FB9179677F1: each entry holds its parser argument's attribute under entry_key."""
    entries = _entries_by_key(_describe(monkeypatch, capsys))
    mismatches = {}
    for action in _described_actions():
        entry = entries.get(_key(action.option_strings, action.dest))
        assert entry is not None, f"no entry for {action.option_strings or action.dest}"
        value = getattr(action, attribute)
        if attribute == "choices" and value is not None:
            value = list(value)
        if entry.get(entry_key, "<missing>") != _as_json(value):
            mismatches[action.dest] = (entry.get(entry_key, "<missing>"), value)
    assert mismatches == {}


def test_option_entry_names_config_field_set(monkeypatch, capsys):
    """REQ-GUI-BDRABCZUK-7FF36222D586: config_field is section.field of the registry row or alias form, else null."""
    entries = _entries_by_key(_describe(monkeypatch, capsys))
    rows = _field_rows_by_dest()
    mismatches = {}
    for action in _described_actions():
        entry = entries[_key(action.option_strings, action.dest)]
        expected = _config_field_name(rows[action.dest]) if action.dest in rows else None
        if entry.get("config_field", "<missing>") != expected:
            mismatches[action.dest] = (entry.get("config_field", "<missing>"), expected)
    assert mismatches == {}


def test_option_entry_kind_of_config_field_argument(monkeypatch, capsys):
    """REQ-GUI-BDRABCZUK-E68C12D7BA1A: kind of an argument setting a config field is its ArgumentKind value."""
    entries = _entries_by_key(_describe(monkeypatch, capsys))
    rows = _field_rows_by_dest()
    mismatches = {}
    for action in _described_actions():
        if action.dest not in rows:
            continue
        entry = entries[_key(action.option_strings, action.dest)]
        expected = rows[action.dest].kind.value
        if entry.get("kind", "<missing>") != expected:
            mismatches[action.dest] = (entry.get("kind", "<missing>"), expected)
    assert rows.keys() & {action.dest for action in _described_actions()}
    assert mismatches == {}


def test_option_entry_kind_of_argument_setting_no_config_field(monkeypatch, capsys):
    """REQ-GUI-BDRABCZUK-D286460E73C0: kind is flag for an argument taking no value, else text."""
    entries = _entries_by_key(_describe(monkeypatch, capsys))
    rows = _field_rows_by_dest()
    others = [action for action in _described_actions() if action.dest not in rows]
    assert others
    mismatches = {}
    for action in others:
        entry = entries[_key(action.option_strings, action.dest)]
        expected = "flag" if action.nargs == 0 else "text"
        if entry.get("kind", "<missing>") != expected:
            mismatches[action.dest] = (entry.get("kind", "<missing>"), expected)
    assert mismatches == {}


def test_schema_version_is_1(monkeypatch, capsys):
    """REQ-GUI-BDRABCZUK-2F9604E909E5: schema_version holds the integer 1."""
    version = _describe(monkeypatch, capsys)["schema_version"]
    assert type(version) is int
    assert version == 1


def _default_stages() -> list[dict]:
    config = PipelineConfig()
    return [{"name": name, "depends_on": list(config.dependencies[name])} for name in config.stages]


def test_stages_list_names_and_default_dependencies(monkeypatch, capsys):
    """REQ-GUI-BDRABCZUK-FF9393044194: stages in stage-number order, each with its default dependencies."""
    assert _describe(monkeypatch, capsys)["stages"] == _default_stages()


def test_input_kinds_list_accepted_values(monkeypatch, capsys):
    """REQ-GUI-BDRABCZUK-BA96C69BC070: input_kinds lists the values --input-kind accepts."""
    assert _describe(monkeypatch, capsys)["input_kinds"] == list(INPUT_KINDS)


def test_describe_options_exits_0(monkeypatch, capsys):
    """REQ-GUI-BDRABCZUK-625545E05181: exit status 0 after the description."""
    status, out, err = _run_main(monkeypatch, capsys, DESCRIBE_OPTION)
    assert status == 0, err
    assert out.strip()


def test_describe_options_runs_no_stage(monkeypatch, capsys, side_effects, tmp_path):
    """REQ-GUI-BDRABCZUK-BC1ACDBFE5CE: no stage runs, even with every stage enabled and an input and output."""
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    _describe(monkeypatch, capsys, "--enable-all-stages", str(input_dir), str(output_dir))
    assert side_effects["orchestrator"] == []
    assert side_effects["streaming"] == []
    assert not output_dir.exists()


def test_describe_options_makes_no_update_check(monkeypatch, capsys, side_effects):
    """REQ-GUI-BDRABCZUK-D37D6562F516: no update check."""
    _describe(monkeypatch, capsys)
    assert side_effects["update_check"] == []


def _changed_stage_dependencies(description: dict) -> list:
    return next(stage["depends_on"] for stage in description["stages"] if stage["name"] == CHANGED_STAGE)


def test_describe_options_takes_nothing_from_env_file(monkeypatch, capsys, tmp_path):
    """REQ-GUI-BDRABCZUK-2EACA8B0DE64: a --env file value does not reach the description."""
    env_file = tmp_path / "describe.env"
    env_file.write_text(f"{DEPENDENCIES_VARIABLE}='{CHANGED_DEPENDENCIES}'\n", encoding="utf-8")
    description = _describe(monkeypatch, capsys, "--env", str(env_file))
    assert _changed_stage_dependencies(description) == PipelineConfig().dependencies[CHANGED_STAGE]


def test_describe_options_takes_nothing_from_process_environment(monkeypatch, capsys):
    """REQ-GUI-BDRABCZUK-501D21FC5BE6: a process environment setting does not reach the description."""
    monkeypatch.setenv(DEPENDENCIES_VARIABLE, CHANGED_DEPENDENCIES)
    description = _describe(monkeypatch, capsys)
    assert _changed_stage_dependencies(description) == PipelineConfig().dependencies[CHANGED_STAGE]
