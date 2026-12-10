#!/usr/bin/env python3
"""Documentation guards for the supported-platform statement (epic PLATFORM).

USER DECISION 2026-12-10: the README states that the pipeline runs on Linux x86-64
only, gives Windows users the WSL2 route and says macOS is not supported yet.

Requirements pinned here (one test per requirement):

* REQ-PLATFORM-BDRABCZUK-BB085811112A - Prerequisites state Linux x86-64 / linux-64 only.
* REQ-PLATFORM-BDRABCZUK-57AF5BB81569 - Installation has a Windows (WSL2) subsection.
* REQ-PLATFORM-BDRABCZUK-A6CDE5AD97E5 - Installation says macOS is not supported yet.

README.md is read as plain text: no package import, no Sphinx build, no network.
"""

from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
README = PROJECT_ROOT / "README.md"


def _installation() -> str:
    text = README.read_text(encoding="utf-8")
    m = re.search(r"^##\s+\d+\.\s+Installation\s*$(.*?)(?=^##\s|\Z)", text, re.MULTILINE | re.DOTALL)
    assert m, "no '## N. Installation' section found in README.md"
    return m.group(1)


def _subsection(section: str, heading_regex: str) -> str:
    m = re.search(rf"^###\s+{heading_regex}\s*$(.*?)(?=^#{{1,3}}\s|\Z)", section, re.MULTILINE | re.DOTALL)
    assert m, f"no '### {heading_regex}' subsection found in the Installation section"
    return m.group(1)


def test_prerequisites_state_linux_64_only() -> None:
    body = _subsection(_installation(), "Prerequisites")
    assert re.search(r"Linux\s+x86-64", body), "Prerequisites must name Linux x86-64"
    assert "linux-64" in body, "Prerequisites must say the BrainVISA neuro-forge packages are linux-64 only"
    assert "neuro-forge" in body


def test_windows_wsl2_subsection() -> None:
    body = _subsection(_installation(), r"Windows \(WSL2\)")
    assert "Ubuntu" in body
    assert "CUDA" in body
    assert "NVIDIA" in body
    assert "/mnt/c" in body
    assert "Linux filesystem" in body


def test_macos_not_supported_yet() -> None:
    section = _installation()
    assert re.search(r"macOS[^\n]*not supported yet", section), "Installation must say macOS is not supported yet"
    assert "Docker image is planned" in section
