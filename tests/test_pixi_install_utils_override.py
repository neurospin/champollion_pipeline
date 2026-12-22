"""install-all keeps the pinned champollion_utils; install-utils overrides it: TASK-INSTALL-BDRABCZUK-F4AF5B1B08FD.

- REQ-INSTALL-BDRABCZUK-B4CFCC28C43B -- the install-all task of pixi.toml does not depend on the
  install-utils task, directly or through another task (user decision 2026-12-21 11:40).
- REQ-INSTALL-BDRABCZUK-D958AF05825E -- docs/installation.md states that ``pixi run install-utils``
  replaces the champollion_utils v0.5.0 installed by pixi with the sibling clone until the next
  pixi install (user decision Q3, 2026-12-21 11:32).

Static checks of ``pixi.toml`` and ``docs/installation.md``: no pixi call, no network.
"""

import re
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parent.parent
PIXI_TOML = ROOT / "pixi.toml"
INSTALLATION_GUIDE = ROOT / "docs" / "installation.md"


def _all_tasks() -> dict[str, object]:
    """Task name -> definition over [tasks] and every [feature.<name>.tasks] table."""
    with PIXI_TOML.open("rb") as handle:
        manifest = tomllib.load(handle)
    tasks = dict(manifest.get("tasks", {}))
    for feature in manifest.get("feature", {}).values():
        for name, body in feature.get("tasks", {}).items():
            tasks.setdefault(name, body)
    return tasks


def _depends_on(body: object) -> list[str]:
    if not isinstance(body, dict):
        return []
    entries = body.get("depends-on", body.get("depends_on", []))
    entries = [entries] if isinstance(entries, (str, dict)) else entries
    return [entry["task"] if isinstance(entry, dict) else entry for entry in entries]


def test_install_all_does_not_reach_install_utils():
    """REQ-INSTALL-BDRABCZUK-B4CFCC28C43B."""
    tasks = _all_tasks()
    assert "install-all" in tasks, "pixi.toml declares no install-all task"
    paths, seen = [["install-all"]], {"install-all"}
    while paths:
        path = paths.pop()
        for dependency in _depends_on(tasks.get(path[-1])):
            assert dependency != "install-utils", f"install-all depends on install-utils via {' -> '.join(path)}"
            if dependency not in seen:
                seen.add(dependency)
                paths.append([*path, dependency])


def test_installation_guide_notes_install_utils_override():
    """REQ-INSTALL-BDRABCZUK-D958AF05825E."""
    paragraphs = re.split(r"\n\s*\n", INSTALLATION_GUIDE.read_text(encoding="utf-8"))
    notes = [
        paragraph
        for paragraph in paragraphs
        if "pixi run install-utils" in paragraph
        and "0.5.0" in paragraph
        and "sibling" in paragraph
        and "next pixi install" in paragraph
    ]
    assert notes, (
        "docs/installation.md has no paragraph stating that 'pixi run install-utils' replaces the "
        "champollion_utils 0.5.0 installed by pixi with the sibling clone until the next pixi install"
    )
