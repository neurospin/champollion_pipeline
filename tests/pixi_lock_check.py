"""Lock check: ``pixi.lock`` must not resolve torch, torchvision or numpy from PyPI.

Standard library only (the caller parses the YAML). Entries are read per environment and platform.
"""

import re

FORBIDDEN_PYPI = frozenset({"torch", "torchvision", "numpy"})


def normalize(name: str) -> str:
    """PEP 503 name: lower case, runs of ``-_.`` become one ``-``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _name_of(location: str, names: dict[str, str]) -> str:
    """Distribution name of a PyPI lock entry: the ``packages`` table first, else the file name."""
    if location in names:
        return normalize(names[location])
    return normalize(location.rsplit("/", 1)[-1].split("-", 1)[0])


def _pypi_names(lock: dict) -> dict[str, str]:
    """Location -> distribution name of the ``packages`` table's PyPI entries."""
    return {
        entry["pypi"]: entry["name"]
        for entry in lock.get("packages") or []
        if isinstance(entry, dict) and "pypi" in entry and "name" in entry
    }


def _platform_violations(entries: list, names: dict[str, str]) -> list[str]:
    """Forbidden distributions among the PyPI entries of one environment and platform."""
    found = (
        _name_of(str(entry["pypi"]), names) for entry in entries or [] if isinstance(entry, dict) and "pypi" in entry
    )
    return [name for name in found if name in FORBIDDEN_PYPI]


def pypi_violations(lock: dict) -> list[str]:
    """Return ``"<env>/<platform>: <package>"`` for every forbidden package a lock entry takes from PyPI."""
    names = _pypi_names(lock)
    violations = []
    for env, body in (lock.get("environments") or {}).items():
        for platform, entries in ((body or {}).get("packages") or {}).items():
            violations += [f"{env}/{platform}: {name}" for name in _platform_violations(entries, names)]
    return violations
