"""The cortical-tiles and brainvisa pixi environments carry the pipeline packages: TASK-INSTALL-BDRABCZUK-F4AF5B1B08FD.

User decision Q2 (2026-12-21 11:32): each of the two environments is usable right after its
pixi install, with the packages its tasks import (REQ-INSTALL-BDRABCZUK-C13F34C1E323 and
REQ-INSTALL-BDRABCZUK-ADF26A0E1CAF, verified by demonstration). Component Requirements:

- REQ-INSTALL-BDRABCZUK-11741D387951 / REQ-INSTALL-BDRABCZUK-B477E5EEE627 -- the cortical-tiles /
  brainvisa environment declares champollion_pipeline as an editable PyPI dependency with path ".".
- REQ-INSTALL-BDRABCZUK-3F2858A68086 -- the cortical-tiles environment declares cortical_tiles as
  an editable PyPI dependency with a local path source.
- REQ-INSTALL-BDRABCZUK-E173ECE29EDD / REQ-INSTALL-BDRABCZUK-7A4075707013 -- the cortical-tiles /
  brainvisa environment declares champollion_utils as a PyPI dependency.
- REQ-INSTALL-BDRABCZUK-E31F33059D68 / REQ-INSTALL-BDRABCZUK-F02A2A162EC9 -- pixi.lock lists those
  packages as PyPI packages of the cortical-tiles / brainvisa environment on each locked platform.

Names are compared after PEP 503 normalisation. Offline: parses ``pixi.toml`` and ``pixi.lock``;
no pixi call, no network, no environment touched.
"""

import pytest

from tests.pixi_manifest_reader import assert_env_declares, assert_env_locks

PIPELINE = "champollion_pipeline"
UTILS = "champollion_utils"
CORTICAL_TILES = "cortical_tiles"
ENVS = ("cortical-tiles", "brainvisa")
LOCKED = {
    "cortical-tiles": (PIPELINE, UTILS, CORTICAL_TILES),
    "brainvisa": (PIPELINE, UTILS),
}


@pytest.mark.parametrize("env_name", ENVS)
def test_env_declares_pipeline_editable_path(env_name):
    """REQ-INSTALL-BDRABCZUK-11741D387951 (cortical-tiles), REQ-INSTALL-BDRABCZUK-B477E5EEE627 (brainvisa)."""
    spec = assert_env_declares(env_name, PIPELINE)
    assert isinstance(spec, dict) and spec.get("path") == ".", (
        f"{PIPELINE} has no path source '.' in pixi.toml: {spec!r}"
    )
    assert spec.get("editable") is True, f"{PIPELINE} is not declared editable in pixi.toml: {spec!r}"


def test_cortical_tiles_env_declares_cortical_tiles_editable_path():
    """REQ-INSTALL-BDRABCZUK-3F2858A68086."""
    spec = assert_env_declares("cortical-tiles", CORTICAL_TILES)
    assert isinstance(spec, dict) and spec.get("path"), (
        f"{CORTICAL_TILES} has no local path source in pixi.toml: {spec!r}"
    )
    assert spec.get("editable") is True, f"{CORTICAL_TILES} is not declared editable in pixi.toml: {spec!r}"


@pytest.mark.parametrize("env_name", ENVS)
def test_env_declares_utils(env_name):
    """REQ-INSTALL-BDRABCZUK-E173ECE29EDD (cortical-tiles), REQ-INSTALL-BDRABCZUK-7A4075707013 (brainvisa)."""
    assert_env_declares(env_name, UTILS)


@pytest.mark.parametrize(("env_name", "name"), [(env, name) for env, names in LOCKED.items() for name in names])
def test_env_locks_package(env_name, name):
    """REQ-INSTALL-BDRABCZUK-E31F33059D68 (cortical-tiles), REQ-INSTALL-BDRABCZUK-F02A2A162EC9 (brainvisa)."""
    assert_env_locks(env_name, name)
