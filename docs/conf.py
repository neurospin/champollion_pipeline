"""Sphinx configuration for Champollion Pipeline documentation."""

import re
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

project = "champollion_pipeline"
copyright = "2026, Neurospin"
author = "Neurospin — Champollion team"


def _release() -> str:
    """The ``pyproject.toml`` version, else the installed one, else ``"unknown"``."""
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    try:
        match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject.read_text(), re.MULTILINE)
    except OSError:
        match = None
    if match:
        return match.group(1)
    try:
        return metadata.version("champollion-pipeline")
    except metadata.PackageNotFoundError:
        return "unknown"


release = _release()

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
    "sphinxcontrib.mermaid",
]

html_theme = "furo"
html_static_path = ["_static"]

myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3
myst_fence_as_directive = {"mermaid"}

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autodoc_mock_imports = [
    "champollion_utils",
    "champollion",
    "soma",
    "numpy",
    "pandas",
    "joblib",
    "cortical_tiles",
    "anatomist",
    "huggingface_hub",
    "torch",
    "matplotlib",
    "tensorboard",
]

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "show-inheritance": True,
}

napoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {
    # Vendored inventory: the strict build must not need network access.
    "python": ("https://docs.python.org/3", "_intersphinx/python3-objects.inv"),
}
intersphinx_timeout = 5
