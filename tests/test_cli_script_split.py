"""
Split of src/champollion_pipeline/cli.py: the ChampollionPipeline script class (parse_args refusals and run-file
settling) moves to its own entry-layer module (TASK-CODE-BDRABCZUK-4996F4E116F1, refactor, pure move).

The reference is cli.py at WIP commit d2dfe0e (TASK-SULCALREC-BDRABCZUK-9971B14A684C landed). The differential tests
read that file with ``git show``, load it under a private module name and compare its ChampollionPipeline with the
class that champollion_pipeline.cli exports now: the --help text, the parser's option records, and the outcome of
parse_args (parsed namespace or exit status, standard output, standard error, log records) for a command line set
built from the reference parser's own option table. They pass on the reference itself; that is the guard.

Requirements:
REQ-CLISPLIT-BDRABCZUK-B0463B445A96 (the class that cli exports is defined outside cli; red until the move),
REQ-CLISPLIT-BDRABCZUK-FDB8BE055BCD (the --help outcome equals the reference),
REQ-CLISPLIT-BDRABCZUK-0F0178E48E47 (the option records equal the reference),
REQ-CLISPLIT-BDRABCZUK-EC8457A72ED0 (the parse_args outcomes equal the reference).
"""

import argparse
import logging

import pytest

from champollion_pipeline import cli
from tests.refactor_guard_helpers import load_reference_or_skip

CLI_MODULE = "champollion_pipeline.cli"
REFERENCE_COMMIT = "d2dfe0e"
REFERENCE_PATH = "src/champollion_pipeline/cli.py"
SAMPLE_TEXT = "sample-value"
SAMPLE_BY_TYPE = {int: "3", float: "0.5"}
OPTION_FIELDS = ("option_strings", "dest", "default", "help", "metavar", "choices", "nargs", "const", "required")
REFUSED_COMMAND_LINES = (
    [],
    ["--dry-run"],
    ["--enable-sulcal-recognition"],
    ["--enable-sulcal-recognition=true"],
    ["--dry-run", "--describe-options"],
    ["--describe-options", "--plan"],
    ["--unknown-option"],
)


@pytest.fixture(scope="module")
def reference_cli(tmp_path_factory):
    """cli.py of commit d2dfe0e, loaded under a private module name."""
    return load_reference_or_skip(tmp_path_factory.mktemp("reference"), REFERENCE_COMMIT, REFERENCE_PATH)


def _option_record(action: argparse.Action) -> tuple:
    """The fields of one parser option that the command line shows or parses, the type by its name."""
    kind = getattr(action.type, "__qualname__", repr(action.type)) if action.type is not None else None
    return (type(action).__name__, kind, *(repr(getattr(action, field)) for field in OPTION_FIELDS))


def _sample_value(action: argparse.Action) -> str:
    """A value for an option that takes one: its first choice, else a value of its type, else a plain text."""
    if action.choices:
        return str(next(iter(action.choices)))
    return SAMPLE_BY_TYPE.get(action.type, SAMPLE_TEXT)


def _command_lines(parser: argparse.ArgumentParser) -> list[list[str]]:
    """One command line per option string of the parser (a sample value when it takes one), then the refusals."""
    lines = []
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        for option in action.option_strings:
            lines.append([option] if action.nargs == 0 else [option, _sample_value(action)])
    return lines + [list(line) for line in REFUSED_COMMAND_LINES]


def _outcome(script_cls, argv, capsys, caplog) -> tuple:
    """What parse_args of a fresh script does with argv: namespace or exit status, stdout, stderr, log records."""
    script = script_cls()
    caplog.clear()
    capsys.readouterr()
    with caplog.at_level(logging.DEBUG):
        try:
            result = ("parsed", sorted((key, repr(value)) for key, value in vars(script.parse_args(argv)).items()))
        except SystemExit as error:
            result = ("exit", error.code)
    out, err = capsys.readouterr()
    records = [(record.name, record.levelname, record.getMessage()) for record in caplog.records]
    return result, out, err, records


def test_cli_script_class_defined_outside_cli():
    """The ChampollionPipeline class that champollion_pipeline.cli exports is defined in another module."""
    assert cli.ChampollionPipeline.__module__ != CLI_MODULE


def test_help_text_equal_reference(reference_cli, capsys, caplog):
    """--help: the same exit status and the same text on each stream as the d2dfe0e ChampollionPipeline."""
    expected = _outcome(reference_cli.ChampollionPipeline, ["--help"], capsys, caplog)
    assert expected[0] == ("exit", 0)
    assert _outcome(cli.ChampollionPipeline, ["--help"], capsys, caplog) == expected


def test_parser_options_equal_reference(reference_cli):
    """The parser holds the d2dfe0e option records, field by field, in the same order."""
    expected = [_option_record(action) for action in reference_cli.ChampollionPipeline().parser._actions]
    assert [_option_record(action) for action in cli.ChampollionPipeline().parser._actions] == expected


def test_parse_args_outcomes_equal_reference(reference_cli, capsys, caplog):
    """Each command line of the set built from the d2dfe0e option table: the same parse_args outcome."""
    lines = _command_lines(reference_cli.ChampollionPipeline().parser)
    mismatches = []
    for argv in lines:
        expected = _outcome(reference_cli.ChampollionPipeline, argv, capsys, caplog)
        actual = _outcome(cli.ChampollionPipeline, argv, capsys, caplog)
        if actual != expected:
            mismatches.append((argv, expected, actual))
    assert len(lines) > len(REFUSED_COMMAND_LINES)
    assert mismatches == []
