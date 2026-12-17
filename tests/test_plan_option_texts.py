"""The --plan help entry and option table rows describe its streaming scan listing.

TASK-PLANFLAG-BDRABCZUK-9236BA70A773, USER DECISIONS 2026-12-16: in streaming mode --plan lists the scans that would
run and processes none (the former --dry-run); it is no longer refused there.

- REQ-PLANFLAG-BDRABCZUK-B5EF07F95145: the --plan entry of champollion-pipeline --help.
- REQ-PLANFLAG-BDRABCZUK-933ACAFCBCBC: the --plan row of the docs/usage.md option table.
- REQ-PLANFLAG-BDRABCZUK-ADB819B52694: the --plan row of the README.md option table.

Each text must name streaming mode and say that --plan lists ("list" or "lists") the scans. The help entry is the help
of the --plan argument of the parser champollion-pipeline parses its command line with. This file is deliberately not
a tests/test_docs_*.py file: ``verify_ignore`` skips those.
"""

import re
from pathlib import Path

import pytest

from champollion_pipeline import cli

pytestmark = pytest.mark.unit  # noqa: V107

ROOT = Path(__file__).resolve().parents[1]
PLAN_OPTION = "--plan"
PLAN_ROW = re.compile(r"^\|\s*`--plan`\s*\|.*$", re.MULTILINE)
STREAMING = re.compile(r"\bstreaming\b", re.IGNORECASE)
LISTS = re.compile(r"\blists?\b", re.IGNORECASE)


def _assert_names_streaming_listing(text: str, where: str) -> None:
    assert STREAMING.search(text), f"{where} does not name streaming mode: {text!r}"
    assert LISTS.search(text), f"{where} does not say that --plan lists the scans: {text!r}"


def _plan_row(path: Path) -> str:
    rows = PLAN_ROW.findall(path.read_text(encoding="utf-8"))
    assert len(rows) == 1, f"{path.name}: {len(rows)} option table rows for --plan"
    return rows[0]


def test_plan_help_entry_names_the_streaming_scan_listing():
    """REQ-PLANFLAG-BDRABCZUK-B5EF07F95145."""
    actions = [action for action in cli.ChampollionPipeline().parser._actions if PLAN_OPTION in action.option_strings]
    assert len(actions) == 1, f"{len(actions)} parser arguments named --plan"
    _assert_names_streaming_listing(actions[0].help or "", "the --plan help entry")


def test_usage_plan_row_names_the_streaming_scan_listing():
    """REQ-PLANFLAG-BDRABCZUK-933ACAFCBCBC."""
    _assert_names_streaming_listing(_plan_row(ROOT / "docs" / "usage.md"), "the docs/usage.md --plan row")


def test_readme_plan_row_names_the_streaming_scan_listing():
    """REQ-PLANFLAG-BDRABCZUK-ADB819B52694."""
    _assert_names_streaming_listing(_plan_row(ROOT / "README.md"), "the README.md --plan row")
