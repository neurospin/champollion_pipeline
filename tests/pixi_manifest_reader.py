"""Offline readers of ``pixi.toml`` and ``pixi.lock`` shared by the pixi tests.

Used by ``tests/test_pixi_editable_packages.py`` and ``tests/test_pixi_editable_packages_part_b.py``.
Parses ``pixi.toml`` with tomllib and ``pixi.lock`` with PyYAML: no pixi call, no network, no
environment touched. Names are PEP 503 normalised. Not a test module (no ``test_`` prefix): never
collected. ``assert_env_declares`` and ``assert_env_locks`` hold the declare and lock assertions
those tests share, failure texts included.
"""

import functools
import re
from pathlib import Path

import tomllib
import yaml

ROOT = Path(__file__).resolve().parent.parent
PIXI_TOML = ROOT / "pixi.toml"
PIXI_LOCK = ROOT / "pixi.lock"


def normalise(name: str) -> str:
    """PEP 503 normalised distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _manifest(pixi_toml: Path) -> dict:
    with pixi_toml.open("rb") as handle:
        return tomllib.load(handle)


def env_pypi_dependencies(env_name: str, pixi_toml: Path = PIXI_TOML) -> dict[str, object]:
    """Map normalised name -> spec over the features composing one environment."""
    manifest = _manifest(pixi_toml)
    env = manifest.get("environments", {}).get(env_name, {})
    if isinstance(env, list):
        env = {"features": env}
    tables = []
    if not env.get("no-default-feature", False):
        tables.append(manifest.get("pypi-dependencies", {}))
    features = manifest.get("feature", {})
    for feature in env.get("features", []):
        tables.append(features.get(feature, {}).get("pypi-dependencies", {}))
    merged = {}
    for table in tables:
        for name, spec in table.items():
            merged[normalise(name)] = spec
    return merged


@functools.lru_cache(maxsize=4)
def _parsed_lock(pixi_lock: Path, _mtime_ns: int) -> dict:
    """pixi.lock as a mapping; ``_mtime_ns`` keys the cache so an edited lock is parsed again."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    with pixi_lock.open(encoding="utf-8") as handle:
        return yaml.load(handle, Loader=loader) or {}


def lock_env_pypi_names(env_name: str, pixi_lock: Path = PIXI_LOCK) -> dict[str, set[str]]:
    """Map platform -> normalised PyPI names pixi.lock locks for one environment.

    In the pixi.lock (v6+) layout, ``environments.<env>.packages.<platform>`` lists
    ``{pypi: <url>}`` entries, and the top-level ``packages`` list maps each ``pypi``
    url to its ``name`` (the url stands in for a name when none is given).
    """
    lock = _parsed_lock(pixi_lock, pixi_lock.stat().st_mtime_ns)
    url_to_name = {
        entry["pypi"]: normalise(entry["name"])
        for entry in lock.get("packages") or []
        if "pypi" in entry and "name" in entry
    }
    platforms = ((lock.get("environments") or {}).get(env_name) or {}).get("packages") or {}
    return {
        platform: {url_to_name.get(entry["pypi"], entry["pypi"]) for entry in entries or [] if "pypi" in entry}
        for platform, entries in platforms.items()
    }


def assert_env_declares(env_name: str, name: str) -> object:
    """Assert a feature of one environment declares ``name`` as a PyPI dependency; return its spec."""
    declared = env_pypi_dependencies(env_name)
    spec = declared.get(normalise(name))
    assert spec is not None, (
        f"{name} is not a PyPI dependency of any feature of the {env_name} environment in pixi.toml "
        f"(declared: {sorted(declared)})"
    )
    return spec


def assert_env_locks(env_name: str, name: str) -> None:
    """Assert pixi.lock locks ``name`` as a PyPI package of one environment on each of its platforms."""
    per_platform = lock_env_pypi_names(env_name)
    assert per_platform, f"pixi.lock locks no platform for the {env_name} environment"
    missing = sorted(p for p, names in per_platform.items() if normalise(name) not in names)
    assert not missing, f"{name} is not locked as a PyPI package of the {env_name} environment on {missing}"
