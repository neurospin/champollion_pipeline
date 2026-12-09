"""docs/usage.md describes the stage 1 use of --njobs (TASK-NTUI-BDRABCZUK-716A6391875C).

REQ-NTUI-BDRABCZUK-18F43EF23F85: the --njobs row of the champollion-pipeline Options table states that --njobs sets
the number of processes of the stage 1 input NIfTI check.
REQ-NTUI-BDRABCZUK-7F9C2ED52AC0: the options table of the Stage 1 section holds a --njobs row whose Default cell names
the CPU count.

Not named tests/test_docs_*.py: verify_ignore leaves those out of the full suite.
"""

from pathlib import Path

import pytest

USAGE = Path(__file__).resolve().parent.parent / "docs" / "usage.md"
NJOBS_ROW_START = "| `--njobs` |"


def _section(text: str, start: str, end: str) -> str:
    """The lines from the heading line starting with start to the next heading line starting with end."""
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith(start))
    last = next(i for i, line in enumerate(lines[first + 1 :], first + 1) if line.startswith(end))
    return "\n".join(lines[first:last])


def _njobs_cells(section: str) -> list[str]:
    """The cells of the one --njobs row of section."""
    rows = [line for line in section.splitlines() if line.startswith(NJOBS_ROW_START)]
    assert len(rows) == 1, f"{len(rows)} --njobs rows"
    return [cell.strip() for cell in rows[0].strip().strip("|").split("|")]


@pytest.mark.unit
def test_pipeline_njobs_row_names_stage1_input_check():
    """REQ-NTUI-BDRABCZUK-18F43EF23F85: the Effect cell (last) names the stage 1 input check and its processes."""
    section = _section(USAGE.read_text(encoding="utf-8"), "## champollion-pipeline reference", "## Stage 1")
    effect = _njobs_cells(section)[-1].lower()
    assert "stage 1 input" in effect and "process" in effect, effect


@pytest.mark.unit
def test_stage1_table_has_njobs_row_defaulting_to_cpu_count():
    """REQ-NTUI-BDRABCZUK-7F9C2ED52AC0: Option | Argument | Default | Effect, the Default cell names the CPU count."""
    section = _section(USAGE.read_text(encoding="utf-8"), "## Stage 1", "## Stage 2")
    default = _njobs_cells(section)[2]
    assert "CPU count" in default, default
