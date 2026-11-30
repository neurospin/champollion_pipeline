"""Kebab-case flags with a deprecated underscore alias (TASK-KEBAB-BDRABCZUK-5C4806CDC6F5).

Requirements: REQ-KEBAB-BDRABCZUK-EC1F25C27A31 (stakeholder: users see kebab-case flags), and the system
Requirements derived from it: help (0817AFEFC39B), same value (22DC1B1D338E), one alias WARNING (16717F747EE8),
no WARNING for the kebab spelling (2491CF709DFD), messages name the kebab spelling (03C7679BFA50).

The flags are declared through flag_aliases.add_kebab_argument on a ScriptBuilder parser, as the stage scripts do.
"""

import logging

import pytest
from champollion_utils.script_builder import ScriptBuilder

from champollion_pipeline.flag_aliases import add_kebab_argument
from tests.log_assertions import PIPELINE_LOGGER_NAME

USAGE_ERROR_STATUS = 2


class _AliasedScript(ScriptBuilder):
    """A stage-script-like builder declaring three kebab flags with deprecated underscore aliases."""

    def __init__(self, output_required: bool = False):
        super().__init__(script_name="aliased_script", description="Test script with aliased flags.")
        add_kebab_argument(self.parser, "--output-path", required=output_required, help="Output folder.")
        add_kebab_argument(self.parser, "--max-count", type=int, default=None, help="Largest count.")
        add_kebab_argument(self.parser, "--keep-going", action="store_true", help="Go on after a failure.")

    def run(self) -> int:
        return 0


def _pipeline_warnings(caplog: pytest.LogCaptureFixture, flag: str) -> list[logging.LogRecord]:
    """WARNING records of a champollion_pipeline logger whose message contains flag."""
    return [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and (record.name == PIPELINE_LOGGER_NAME or record.name.startswith(PIPELINE_LOGGER_NAME + "."))
        and flag in record.getMessage()
    ]


def test_help_shows_kebab_spelling_only():
    help_text = _AliasedScript().parser.format_help()

    for kebab, underscore in (
        ("--output-path", "--output_path"),
        ("--max-count", "--max_count"),
        ("--keep-going", "--keep_going"),
    ):
        assert kebab in help_text
        assert underscore not in help_text


@pytest.mark.parametrize(
    ("kebab_argv", "underscore_argv", "dest"),
    [
        (["--output-path", "/data/out"], ["--output_path", "/data/out"], "output_path"),
        (["--output-path=/data/out"], ["--output_path=/data/out"], "output_path"),
        (["--max-count", "7"], ["--max_count", "7"], "max_count"),
        (["--keep-going"], ["--keep_going"], "keep_going"),
    ],
)
def test_underscore_spelling_parses_to_kebab_value(kebab_argv, underscore_argv, dest):
    kebab_args = _AliasedScript().parse_args(kebab_argv)
    underscore_args = _AliasedScript().parse_args(underscore_argv)

    assert getattr(underscore_args, dest) == getattr(kebab_args, dest)
    assert vars(underscore_args) == vars(kebab_args)


def test_underscore_spelling_logs_one_warning_naming_kebab_spelling(caplog):
    script = _AliasedScript()

    with caplog.at_level(logging.WARNING):
        script.parse_args(["--output_path", "/data/out"])

    assert len(_pipeline_warnings(caplog, "--output-path")) == 1


def test_repeated_underscore_spelling_logs_one_warning(caplog):
    script = _AliasedScript()

    with caplog.at_level(logging.WARNING):
        script.parse_args(["--output_path", "/data/a", "--output_path", "/data/b"])

    assert len(_pipeline_warnings(caplog, "--output-path")) == 1


def test_two_underscore_flags_log_one_warning_each(caplog):
    script = _AliasedScript()

    with caplog.at_level(logging.WARNING):
        script.parse_args(["--output_path", "/data/out", "--max_count", "3"])

    assert len(_pipeline_warnings(caplog, "--output-path")) == 1
    assert len(_pipeline_warnings(caplog, "--max-count")) == 1
    assert _pipeline_warnings(caplog, "--keep-going") == []


def test_kebab_spelling_logs_no_warning(caplog):
    script = _AliasedScript()

    with caplog.at_level(logging.WARNING):
        script.parse_args(["--output-path", "/data/out", "--max-count", "3", "--keep-going"])

    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    for flag in ("--output-path", "--output_path", "--max-count", "--max_count", "--keep-going", "--keep_going"):
        assert [record for record in warnings if flag in record.getMessage()] == []


def test_missing_required_flag_error_names_kebab_spelling(capsys):
    script = _AliasedScript(output_required=True)

    with pytest.raises(SystemExit) as stop:
        script.parse_args([])

    assert stop.value.code == USAGE_ERROR_STATUS
    assert "--output-path" in capsys.readouterr().err


def test_invalid_value_by_underscore_spelling_error_names_kebab_spelling(capsys):
    script = _AliasedScript()

    with pytest.raises(SystemExit) as stop:
        script.parse_args(["--max_count", "seven"])

    assert stop.value.code == USAGE_ERROR_STATUS
    assert "--max-count" in capsys.readouterr().err
