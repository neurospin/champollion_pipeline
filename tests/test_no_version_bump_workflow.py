#!/usr/bin/env python3
"""
No GitHub workflow pushes a version-bump commit.

Run with: pixi run test-specific tests/test_no_version_bump_workflow.py

User decision (2026-12-11): versions come only from `alm release cut`. The
automatic patch-bump workflow added a commit to main after every push, so main
could not fast-forward to WIP.

REQ-RELEASE-BDRABCZUK-EEF2DAB3D3EB: the repository shall contain no workflow
under .github/workflows/ that pushes a version-bump commit: no file named
bump-version.yml and no step that both edits a `version =` line and runs
`git push`.
"""

import re
from pathlib import Path

import yaml

WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / ".github" / "workflows"

_VERSION_EDIT = re.compile(r"version\s*=")
_GIT_PUSH = re.compile(r"\bgit\s+push\b")


def _workflow_files() -> list[Path]:
    return sorted(path for path in WORKFLOWS_DIR.rglob("*") if path.is_file() and path.suffix in {".yml", ".yaml"})


def _run_scripts(workflow: Path) -> list[str]:
    document = yaml.safe_load(workflow.read_text(encoding="utf-8")) or {}
    scripts = []
    for job in (document.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            if isinstance(step.get("run"), str):
                scripts.append(step["run"])
    return scripts


def test_no_bump_version_workflow_file():
    named = [str(path.relative_to(WORKFLOWS_DIR)) for path in WORKFLOWS_DIR.rglob("bump-version.*")]
    assert not named, f"workflow files named bump-version found: {named}"


def test_no_step_edits_version_and_pushes():
    offenders = [
        str(workflow.relative_to(WORKFLOWS_DIR))
        for workflow in _workflow_files()
        for script in _run_scripts(workflow)
        if _VERSION_EDIT.search(script) and _GIT_PUSH.search(script)
    ]
    assert not offenders, f"workflow steps that edit a version line and run git push: {offenders}"
