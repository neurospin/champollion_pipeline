"""cortical_tiles runtime dependencies installed as conda packages in the default pixi environment.

Task TASK-CONDADEPS-BDRABCZUK-DF22065CA662 (PR #17): p-tqdm, dico_toolbox,
colorado and point-cloud-pattern-mining come from the neuro-forge conda
channel; the default environment neither declares nor locks any of them, or
the deprecated ``sklearn`` shim, as a PyPI package (the former git pins and the
sklearn override are gone). Other PyPI dependencies of the default environment
(the editable in-repo packages of TASK-INSTALL) are out of scope here. The env SIF
installs the default environment from ``pixi.lock``, so the lock must carry the
four as conda packages on every platform it locks for that environment.

Requirement ids are in each test's docstring.

Offline: reads ``pixi.toml`` and ``pixi.lock`` as text; no pixi call, no network.
"""

import re
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parent.parent
PIXI_TOML = ROOT / "pixi.toml"
PIXI_LOCK = ROOT / "pixi.lock"

CORTICAL_TILES_CONDA_DEPS = (
    "p-tqdm",
    "dico_toolbox",
    "colorado",
    "point-cloud-pattern-mining",
)
FORMER_PYPI_DEPS = (*CORTICAL_TILES_CONDA_DEPS, "sklearn")
CONDA_SUFFIXES = (".conda", ".tar.bz2")


def _normalise(name):
    """PEP 503 normalised distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _manifest():
    with PIXI_TOML.open("rb") as handle:
        return tomllib.load(handle)


def _default_env_feature_tables():
    """The manifest tables of the features composing the default environment.

    The top-level default feature counts unless the environment sets
    ``no-default-feature``.
    """
    manifest = _manifest()
    env = manifest.get("environments", {}).get("default", {})
    if isinstance(env, list):
        env = {"features": env}
    tables = []
    if not env.get("no-default-feature", False):
        tables.append(manifest)
    features = manifest.get("feature", {})
    tables.extend(features.get(feature, {}) for feature in env.get("features", []))
    return tables


def _default_env_declared(key):
    """Map normalised name -> spec of ``key`` over the default env's features."""
    merged = {}
    for table in _default_env_feature_tables():
        for name, spec in table.get(key, {}).items():
            merged[_normalise(name)] = spec
    return merged


def _default_env_pypi_declarations():
    """Map normalised name -> where declared, for every PyPI dependency of the default env's features.

    Target tables (``[target.<platform>.pypi-dependencies]``) count too.
    """
    found = {}
    for table in _default_env_feature_tables():
        for name in table.get("pypi-dependencies", {}):
            found.setdefault(_normalise(name), []).append("pypi-dependencies")
        for target, target_table in table.get("target", {}).items():
            for name in target_table.get("pypi-dependencies", {}):
                found.setdefault(_normalise(name), []).append(f"target.{target}.pypi-dependencies")
    return found


def _conda_name(url):
    """Package name of a conda archive URL (``<name>-<version>-<build>.conda``)."""
    filename = url.rsplit("/", 1)[-1]
    for suffix in CONDA_SUFFIXES:
        if filename.endswith(suffix):
            filename = filename[: -len(suffix)]
            break
    return _normalise(filename.rsplit("-", 2)[0])


def _is_top_level_key(line):
    """True for a column-0 YAML mapping key (``packages:``), not a ``- `` item."""
    return bool(line) and not line.startswith((" ", "- ", "#"))


def _lock_pypi_url_names(lines):
    """Map ``- pypi: <url>`` -> normalised name from the top-level ``packages`` block."""
    url_to_name = {}
    in_packages = False
    current_url = None
    for line in lines:
        if _is_top_level_key(line):
            in_packages = line == "packages:"
            current_url = None
            continue
        if not in_packages:
            continue
        if line.startswith("- "):
            current_url = line[len("- pypi: ") :] if line.startswith("- pypi: ") else None
        elif current_url and line.startswith("  name: "):
            url_to_name[current_url] = _normalise(line[len("  name: ") :].strip())
            current_url = None
    return url_to_name


def _lock_default_env_packages():
    """Map platform -> {"conda": names, "pypi": names} locked for the default env.

    Line-based reading of the pixi.lock (v6+) layout: the ``environments``
    block lists ``- conda: <url>`` and ``- pypi: <url>`` per platform; a conda
    name comes from its archive file name, a PyPI name from the ``name:`` line
    of its entry in the top-level ``packages`` block (the URL when absent).
    """
    lines = PIXI_LOCK.read_text(encoding="utf-8").splitlines()
    url_to_name = _lock_pypi_url_names(lines)
    per_platform = {}
    section = None
    env = None
    platform = None
    for line in lines:
        if _is_top_level_key(line):
            section = line
            continue
        if section != "environments:":
            continue
        if re.match(r"^  \S", line):
            env = line.strip().rstrip(":")
            platform = None
        elif env == "default" and re.match(r"^      \S.*:$", line):
            platform = line.strip().rstrip(":")
            per_platform[platform] = {"conda": set(), "pypi": set()}
        elif env == "default" and platform and line.startswith("      - conda: "):
            per_platform[platform]["conda"].add(_conda_name(line[len("      - conda: ") :].strip()))
        elif env == "default" and platform and line.startswith("      - pypi: "):
            url = line[len("      - pypi: ") :].strip()
            per_platform[platform]["pypi"].add(url_to_name.get(url, url))
    return per_platform


@pytest.mark.parametrize("name", CORTICAL_TILES_CONDA_DEPS)
def test_default_env_declares_conda_dependency(name):
    """REQ-CONDADEPS-BDRABCZUK-9E5FC67FF12D: default env declares each dependency as conda."""
    declared = _default_env_declared("dependencies")
    assert _normalise(name) in declared, (
        f"{name} is not a conda dependency of any feature of the default "
        f"environment in pixi.toml (declared: {sorted(declared)})"
    )


@pytest.mark.parametrize("name", FORMER_PYPI_DEPS)
def test_default_env_declares_no_pypi_dependency(name):
    """REQ-CONDADEPS-BDRABCZUK-58FEEBF001C0: default env declares none as PyPI."""
    declared = _default_env_pypi_declarations()
    assert _normalise(name) not in declared, (
        f"{name} is still a PyPI dependency of the default environment in pixi.toml ({declared[_normalise(name)]})"
    )


@pytest.mark.parametrize("name", CORTICAL_TILES_CONDA_DEPS)
def test_default_env_locks_conda_package(name):
    """REQ-CONDADEPS-BDRABCZUK-84169F92406C: pixi.lock: each a conda package of the default env."""
    per_platform = _lock_default_env_packages()
    assert per_platform, "pixi.lock locks no platform for the default environment"
    missing = sorted(p for p, packages in per_platform.items() if _normalise(name) not in packages["conda"])
    assert not missing, f"{name} is not locked as a conda package of the default environment on {missing}"


@pytest.mark.parametrize("name", FORMER_PYPI_DEPS)
def test_default_env_locks_no_pypi_package(name):
    """REQ-CONDADEPS-BDRABCZUK-3E37DD6BBBED: pixi.lock: none a PyPI package of the default env."""
    per_platform = _lock_default_env_packages()
    assert per_platform, "pixi.lock locks no platform for the default environment"
    locked = sorted(p for p, packages in per_platform.items() if _normalise(name) in packages["pypi"])
    assert not locked, f"{name} is still locked as a PyPI package of the default environment on {locked}"
