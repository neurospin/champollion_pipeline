"""README guard (TASK-READMEINST): the Quick start shows the install step before the first run command."""

from __future__ import annotations

import re
from pathlib import Path

from tests.docs_test_helpers import first_section

README = Path(__file__).resolve().parents[1] / "README.md"
INSTALL_CMD = "pixi run install-all"
RUN_CMD = "champollion-pipeline"


def _quick_start() -> str:
    return first_section(README.read_text(encoding="utf-8"))


def _run_command_start(section: str) -> int:
    """Offset of the first ``pixi run champollion-pipeline`` command line of the section."""
    m = re.search(r"^[ \t]*pixi run " + re.escape(RUN_CMD) + r"(?![\w-])", section, re.MULTILINE)
    assert m, "no 'pixi run champollion-pipeline' command in the Quick start"
    return m.start()


def test_quick_start_installs_before_first_run_command() -> None:
    section = _quick_start()
    install = section.find(INSTALL_CMD)
    assert install != -1, f"the Quick start has no '{INSTALL_CMD}' step"
    assert install < _run_command_start(section), "the Quick start runs champollion-pipeline before the install step"


def test_quick_start_links_the_full_installation_guide() -> None:
    section = _quick_start()
    assert "[Installation](#1-installation)" in section
    assert "./install.sh" in section
    assert re.search(r"^## 1\. Installation$", README.read_text(encoding="utf-8"), re.MULTILINE)
