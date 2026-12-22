"""No documentation page and no e2e config names the removed skeleton-with-hull path.

TASK-HULLDROP-BDRABCZUK-B017A142A143.

Release 1.0.1, USER DECISION 2026-12-17 17:33: skeleton_with_hull dropped entirely. Requirement ids are given in each
test's docstring. Not named tests/test_docs_*.py: verify_ignore leaves those out of the full suite.
"""

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit  # noqa: V107

REPO = Path(__file__).resolve().parents[1]
HULL_PATTERN = re.compile(r"(sk|skeleton)[-_]with[-_]hull")
E2E_PIPELINE_YAML = REPO / "scripts" / "e2e" / "pipeline.yaml"
FIELD = "path_sk_with_hull"


def _hull_lines(relative: str) -> list[str]:
    """The lines of the file at ``relative`` (from the repository root) that match HULL_PATTERN, numbered."""
    lines = (REPO / relative).read_text(encoding="utf-8").splitlines()
    return [f"{number}: {line}" for number, line in enumerate(lines, start=1) if HULL_PATTERN.search(line)]


def test_readme_names_no_hull_path():
    """REQ-HULLDROP-BDRABCZUK-9C2173C1A8C1."""
    assert _hull_lines("README.md") == []


def test_usage_names_no_hull_path():
    """REQ-HULLDROP-BDRABCZUK-BC105533211D."""
    assert _hull_lines("docs/usage.md") == []


def test_workflow_names_no_hull_path():
    """REQ-HULLDROP-BDRABCZUK-4C0F5CE028DA."""
    assert _hull_lines("docs/workflow.md") == []


def test_e2e_pipeline_yaml_holds_no_hull_key():
    """REQ-HULLDROP-BDRABCZUK-217FEB27CDE0."""
    dataset = yaml.safe_load(E2E_PIPELINE_YAML.read_text(encoding="utf-8"))["dataset"]
    assert FIELD not in dataset, f"{E2E_PIPELINE_YAML.name} dataset holds {FIELD}: {dataset[FIELD]!r}"
