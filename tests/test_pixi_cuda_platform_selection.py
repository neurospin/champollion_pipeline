"""Tests for REQ-PIXICFG-02 — restore CUDA-vs-CPU pytorch selection in pixi.toml.

The artifact under test is ``pixi.toml``'s ``[workspace] platforms`` list
(and, for the docs-env-scoping clause, ``[feature.docs]``'s own
``platforms`` list).

Background: commit ``8af06e4``/``8af0c04`` (see REQ-PIXICFG-01/TASK-047's
ledger note) simplified the workspace's dual-platform declaration:

.. code-block:: toml

    platforms = [
      { name = "linux-64-cuda", platform = "linux-64", cuda = "13.2" },
      { name = "linux-64u", platform = "linux-64" }]

down to a single bare-string entry:

.. code-block:: toml

    platforms = ["linux-64"]

That removed pixi's only mechanism for choosing a ``pytorch-*-cuda*`` conda
build variant over a ``pytorch-*-cpu_*`` one for the plain ``pytorch``
dependency already declared under ``[feature.embeddings.dependencies]`` —
confirmed this session: with the single-platform manifest, ``pytorch``
always resolves to a ``cpu_mkl`` build, even on a CUDA-capable machine.

Satisfying REQ-PIXICFG-02 requires:
  (a) ``[workspace] platforms`` is restored to more than one platform entry,
      with at least one being a named-platform table carrying an inline
      ``cuda = "..."`` virtual-package floor (pixi's documented, current
      mechanism for CUDA/CPU build-variant selection — NOT the deprecated
      ``[system-requirements]`` table);
  (b) ``[feature.docs]`` declares its own single-entry ``platforms`` list,
      so the ``docs`` environment (which has no CUDA-relevant dependency)
      keeps solving against exactly one platform instead of being forced
      to solve against every platform in the now-multi-platform workspace
      list — the regression that (incorrectly) motivated the original
      single-platform simplification.
"""

import re
from pathlib import Path

import pytest
import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
PIXI_TOML = REPO_ROOT / "pixi.toml"
PIXI_LOCK = REPO_ROOT / "pixi.lock"


@pytest.fixture(scope="module")
def pixi_config() -> dict:
    """Parsed contents of the pipeline's ``pixi.toml``."""
    with PIXI_TOML.open("rb") as handle:
        return tomllib.load(handle)


def _has_cuda_platform_entry(platforms: list) -> bool:
    """True if any entry in a ``platforms`` list is a table with a ``cuda`` key."""
    return any(isinstance(entry, dict) and "cuda" in entry for entry in platforms)


@pytest.mark.smoke
class TestWorkspaceCudaPlatformSelection:
    """REQ-PIXICFG-02: [workspace] platforms restores CUDA-vs-CPU selection."""

    def test_pixi_toml_exists(self):
        assert PIXI_TOML.is_file(), f"{PIXI_TOML} not found"

    def test_workspace_declares_more_than_one_platform(self, pixi_config):
        """[workspace] platforms is not the single bare-string ["linux-64"] list."""
        platforms = pixi_config["workspace"]["platforms"]
        assert len(platforms) > 1, (
            "pixi.toml's [workspace] platforms has only one entry "
            f"({platforms!r}); the CUDA-vs-CPU platform declaration removed "
            "by the single-platform simplification has not been restored"
        )

    def test_workspace_has_a_named_platform_with_cuda_floor(self, pixi_config):
        """At least one [workspace] platforms entry is a table with a 'cuda' key.

        This is pixi's current, documented mechanism (a named platform with
        an inline ``cuda = "X.Y"`` virtual-package requirement) for letting
        the solver pick a CUDA build variant of the plain ``pytorch``
        dependency on CUDA-capable machines. The old ``[system-requirements]``
        table is a different, deprecated mechanism and does not satisfy this.
        """
        platforms = pixi_config["workspace"]["platforms"]
        assert _has_cuda_platform_entry(platforms), (
            f"pixi.toml's [workspace] platforms has no named-platform table entry carrying a 'cuda' key ({platforms!r})"
        )


@pytest.mark.smoke
class TestDocsFeaturePlatformScoping:
    """REQ-PIXICFG-02: [feature.docs] stays scoped to a single platform.

    Restoring a multi-platform [workspace] list must not force the docs
    environment (which has no CUDA-relevant dependency) to solve against
    more than one platform — that regression is what (incorrectly)
    motivated the original single-platform simplification.
    """

    def test_docs_feature_declares_its_own_single_platform(self, pixi_config):
        docs_feature = pixi_config.get("feature", {}).get("docs", {})
        docs_platforms = docs_feature.get("platforms")
        assert docs_platforms is not None, (
            "pixi.toml's [feature.docs] does not declare its own 'platforms' "
            "list; once [workspace] platforms has more than one entry, the "
            "docs environment would be solved against all of them"
        )
        assert len(docs_platforms) == 1, (
            f"pixi.toml's [feature.docs] platforms is {docs_platforms!r}; "
            "expected exactly one platform so the docs environment isn't "
            "solved against CUDA-selection platforms it doesn't need"
        )


# Task TASK-CONDADEPS-BDRABCZUK-DF22065CA662 (PR #17): one named platform per
# CUDA major version, each pulling the GPU build of PyTorch.
CUDA_PLATFORMS = {"linux-64-cuda13": "13", "linux-64-cuda12": "12"}


def _named_platform(platforms: list, name: str) -> dict:
    """The ``platforms`` table entry called ``name`` ({} when absent)."""
    return next((entry for entry in platforms if isinstance(entry, dict) and entry.get("name") == name), {})


@pytest.mark.smoke
@pytest.mark.parametrize("name", CUDA_PLATFORMS)
def test_workspace_declares_cuda_platform(pixi_config, name):
    """REQ-CONDADEPS-BDRABCZUK-7C13CCABFA07 (cuda13), REQ-CONDADEPS-BDRABCZUK-A007427E466F (cuda12).

    [workspace] platforms declares ``name`` as linux-64 with its CUDA major version.
    """
    entry = _named_platform(pixi_config["workspace"]["platforms"], name)
    assert entry.get("platform") == "linux-64", f"pixi.toml declares no linux-64 platform named {name!r}: {entry!r}"
    assert str(entry.get("cuda")) == CUDA_PLATFORMS[name], (
        f"platform {name!r} requires cuda {entry.get('cuda')!r}, expected {CUDA_PLATFORMS[name]!r}"
    )


@pytest.mark.smoke
@pytest.mark.parametrize("name", CUDA_PLATFORMS)
def test_cuda_platform_target_declares_pytorch_gpu(pixi_config, name):
    """REQ-CONDADEPS-BDRABCZUK-42A3326E018C: CUDA platform target declares pytorch-gpu."""
    dependencies = pixi_config.get("target", {}).get(name, {}).get("dependencies", {})
    assert "pytorch-gpu" in dependencies, (
        f"[target.{name}.dependencies] in pixi.toml does not declare pytorch-gpu (found {sorted(dependencies)})"
    )


# A locked conda file is ``<name>-<version>-<build>.conda`` (or ``.tar.bz2``);
# a CUDA build of pytorch has a build string starting with ``cuda`` (e.g.
# ``cuda129_mkl_py311_...``), a CPU build ``cpu_`` (e.g. ``cpu_mkl_py314_...``).
_PYTORCH_CONDA_FILE = re.compile(r"/pytorch-(?P<version>[^-/]+)-(?P<build>[^-/]+)\.(?:conda|tar\.bz2)$")


def _locked_pytorch_builds() -> dict:
    """Map (environment, platform) -> pytorch conda build string locked in pixi.lock.

    Line-based reading of the pixi.lock (v6+) ``environments`` block: an
    environment name at indent 2, a platform name at indent 6 under
    ``packages:``, then ``- conda: <url>`` lines. Pairs without a pytorch
    conda package are absent.
    """
    builds = {}
    environment = platform = None
    in_environments = False
    for line in PIXI_LOCK.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith(" "):
            in_environments = line == "environments:"
            continue
        if not in_environments:
            continue
        if re.fullmatch(r"  [^ :][^:]*:", line):
            environment, platform = line.strip()[:-1], None
        elif re.fullmatch(r"      [^ -][^:]*:", line):
            platform = line.strip()[:-1]
        elif platform and line.lstrip().startswith("- conda: "):
            match = _PYTORCH_CONDA_FILE.search(line.strip())
            if match:
                builds[(environment, platform)] = match.group("build")
    return builds


@pytest.mark.smoke
@pytest.mark.parametrize("name", CUDA_PLATFORMS)
def test_cuda_platform_locks_cuda_pytorch_build(name):
    """REQ-CONDADEPS-BDRABCZUK-E741BCD22AC8: CUDA PyTorch build locked on the CUDA platforms.

    On ``name``, each environment of pixi.lock locking a pytorch conda package
    locks a build whose build string starts with ``cuda``.
    """
    builds = {env: build for (env, platform), build in _locked_pytorch_builds().items() if platform == name}
    assert builds, f"pixi.lock locks no pytorch conda package on platform {name!r}"
    cpu = {env: build for env, build in sorted(builds.items()) if not build.startswith("cuda")}
    assert not cpu, f"on platform {name!r}, pixi.lock locks a non-CUDA pytorch build in {cpu}"
