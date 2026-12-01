"""champollion-pipeline --describe-options: every command-line option as one JSON object, for a command builder.

describe_options walks the parser champollion-pipeline parses its command line with, so an option added to the
parser later is described without an edit here. Each entry mirrors its argparse action (flags, dest, metavar,
nargs, choices, default, help) and adds the value kind and the config field the option sets (the CONFIG_ARGUMENTS
row or PATH_ALIASES form defining it, else null). The object also lists the stages with their default
dependencies and the accepted input kinds.

cli.py adds the option right after --dry-run and calls exit_if_describe_asked before parsing, so the description
is printed and the process exits 0 before the update check, the --env file read and any stage.
"""

import argparse
import json
import sys
from collections.abc import Sequence

from champollion_pipeline.cli_options import CONFIG_ARGUMENTS, PATH_ALIASES, ConfigArgument
from champollion_pipeline.config import PipelineConfig
from champollion_pipeline.input_kind_choice import INPUT_KINDS

DESCRIBE_OPTION = "--describe-options"
SCHEMA_VERSION = 1
DESCRIBE_HELP = (
    "Print every option of this command as one JSON object (schema_version 1) for a command builder, then exit"
)
FLAG_KIND = "flag"
TEXT_KIND = "text"
ARGUMENT_SEPARATOR = "--"


def add_describe_option(parser: argparse.ArgumentParser) -> None:
    """Add --describe-options; its default is SUPPRESS, so the parsed namespace has no describe_options."""
    parser.add_argument(DESCRIBE_OPTION, action="store_true", default=argparse.SUPPRESS, help=DESCRIBE_HELP)


def is_describe_asked(argv: Sequence[str]) -> bool:
    """True when a token of argv before the first lone "--" is exactly --describe-options."""
    for token in argv:
        if token == ARGUMENT_SEPARATOR:
            return False
        if token == DESCRIBE_OPTION:
            return True
    return False


def _config_rows_by_dest() -> dict[str, ConfigArgument]:
    """Registry row of the config field each argument dest sets, the PATH_ALIASES forms included."""
    rows = {row.dest: row for row in CONFIG_ARGUMENTS}
    rows_by_field = {row.field_name: row for row in CONFIG_ARGUMENTS}
    for alias in PATH_ALIASES:
        for _name, dest in alias.forms:
            rows[dest] = rows_by_field[alias.field_name]
    return rows


def _describe_action(action: argparse.Action, rows_by_dest: dict[str, ConfigArgument]) -> dict:
    """One options entry: the action's attributes as set, then its kind and config field."""
    row = rows_by_dest.get(action.dest)
    if row is not None:
        kind = row.kind.value
        config_field = f"{'dataset' if row.is_dataset_field else 'pipeline'}.{row.field_name}"
    else:
        kind = FLAG_KIND if action.nargs == 0 else TEXT_KIND
        config_field = None
    metavar = list(action.metavar) if isinstance(action.metavar, tuple) else action.metavar
    return {
        "flags": list(action.option_strings),
        "dest": action.dest,
        "metavar": metavar,
        "nargs": action.nargs,
        "choices": None if action.choices is None else list(action.choices),
        "default": action.default,
        "help": action.help,
        "kind": kind,
        "config_field": config_field,
    }


def _describe_stages() -> list[dict]:
    """Each stage name, in stage-number order, with its default dependencies."""
    config = PipelineConfig()
    return [{"name": name, "depends_on": list(config.dependencies[name])} for name in config.stages]


def describe_options(parser: argparse.ArgumentParser) -> dict:
    """The description of parser's arguments (all but --help and --describe-options), stages and input kinds."""
    rows_by_dest = _config_rows_by_dest()
    options = [
        _describe_action(action, rows_by_dest)
        for action in parser._actions
        if not isinstance(action, argparse._HelpAction) and DESCRIBE_OPTION not in action.option_strings
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "options": options,
        "stages": _describe_stages(),
        "input_kinds": list(INPUT_KINDS),
    }


def exit_if_describe_asked(parser: argparse.ArgumentParser, argv: Sequence[str]) -> None:
    """When argv asks for --describe-options, print the description as JSON and exit 0; else do nothing."""
    if not is_describe_asked(argv):
        return
    sys.stdout.write(json.dumps(describe_options(parser), indent=2) + "\n")
    sys.stdout.flush()
    parser.exit(0)
