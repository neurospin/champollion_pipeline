"""The Stage 1 --no-sulcal-recognition row of docs/usage.md (TASK-SULCALREC-BDRABCZUK-AB850FC13945).

REQ-SULCALREC-BDRABCZUK-F8D6C03C0DC7: the Stage 1 options table holds a --no-sulcal-recognition row whose Default
cell contains the text "sulcal recognition runs" (sulcal recognition is on by default, USER DECISION 2026-12-17).

The table reader is the one of tests/test_usage_stage_options.py. Not named tests/test_docs_*.py: verify_ignore
leaves those out of the full suite.
"""

import pytest

from tests.test_usage_stage_options import _OPTION_STRING, _options_table

pytestmark = pytest.mark.unit  # noqa: V107

STAGE1_COMMAND = "champollion-morphologist"
OPT_OUT = "--no-sulcal-recognition"
DEFAULT_TEXT = "sulcal recognition runs"


def test_stage1_row_states_sulcal_recognition_runs_by_default() -> None:
    rows = [row for row in _options_table(STAGE1_COMMAND) if OPT_OUT in _OPTION_STRING.findall(row[0])]
    assert len(rows) == 1, f"the Stage 1 options table of docs/usage.md holds {len(rows)} {OPT_OUT} rows, expected 1"
    default = rows[0][2]
    assert DEFAULT_TEXT in default, f"the {OPT_OUT} Default cell does not contain {DEFAULT_TEXT!r}: {default!r}"
