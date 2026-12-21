"""The repository's ``pixi.lock`` takes torch, torchvision and numpy from conda, never from PyPI."""

from pathlib import Path

import pytest
import yaml

from tests.pixi_lock_check import FORBIDDEN_PYPI, pypi_violations

LOCK = Path(__file__).resolve().parent.parent / "pixi.lock"
WHEEL = "https://files.pythonhosted.org/packages/aa/bb/{file}"


def _lock(envs: dict[str, dict[str, list[dict]]], packages: list[dict]) -> dict:
    """A minimal v7 lock: ``envs`` maps env -> platform -> entries."""
    return {
        "version": 7,
        "environments": {env: {"packages": platforms} for env, platforms in envs.items()},
        "packages": packages,
    }


def _pypi(name: str, filename: str) -> dict:
    return {"pypi": WHEEL.format(file=filename), "name": name, "version": "1.0"}


def test_refuses_pypi_torch_numpy_fixture():
    torch = _pypi("torch", "torch-2.5.0-cp311-cp311-manylinux1_x86_64.whl")
    numpy = _pypi("numpy", "numpy-1.26.4-cp311-cp311-manylinux2014_x86_64.whl")
    vision = _pypi("torchvision", "torchvision-0.20.0-cp311-cp311-manylinux1_x86_64.whl")
    lock = _lock(
        {
            "default": {"linux-64": [{"pypi": torch["pypi"]}, {"pypi": numpy["pypi"]}]},
            "gpu": {"linux-64-cuda12": [{"pypi": vision["pypi"]}]},
        },
        [torch, numpy, vision],
    )
    found = " ".join(pypi_violations(lock))
    assert len(pypi_violations(lock)) == 3
    for name in sorted(FORBIDDEN_PYPI):
        assert name in found
    assert "gpu/linux-64-cuda12" in found


def test_names_are_pep503_normalised():
    entry = _pypi("TorchVision", "TorchVision-0.20.0-py3-none-any.whl")
    numpy = _pypi("NumPy", "NumPy-1.26.4-py3-none-any.whl")
    lock = _lock({"default": {"linux-64": [{"pypi": entry["pypi"]}, {"pypi": numpy["pypi"]}]}}, [entry, numpy])
    assert len(pypi_violations(lock)) == 2


def test_accepts_conda_torch_and_other_pypi_packages():
    conda_torch = {
        "conda": "https://conda.anaconda.org/conda-forge/linux-64/pytorch-2.5.0-cuda.conda",
        "name": "pytorch",
    }
    other = _pypi("requests", "requests-2.32.0-py3-none-any.whl")
    lock = _lock(
        {"default": {"linux-64": [{"conda": conda_torch["conda"]}, {"pypi": other["pypi"]}]}}, [conda_torch, other]
    )
    assert pypi_violations(lock) == []


def test_repository_lock_has_no_pypi_torch_numpy():
    lock = yaml.load(LOCK.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    violations = pypi_violations(lock)
    if violations:
        pytest.fail("pixi.lock takes these from PyPI, use conda-forge: " + "; ".join(violations))
