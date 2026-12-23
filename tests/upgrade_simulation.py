"""Local, network-free simulation of a v1.0.0 install upgraded with its own ``pixi run update``.

Used by tests/test_upgrade_from_v1_0_0.py (TASK-INSTALL-BDRABCZUK-F3F4A921FA38). The rosette
scripts/e2e/upgrade_test.sh is the real demonstration; this is its cheap local stand-in.

Layout under ``root`` (a pytest temporary directory, a few MB):

* ``origins/``: throw-away git repositories standing in for GitHub. ``champollion`` (V1) and
  ``cortical_tiles`` each hold two commits: the one v1.0.0 pins and a later one. ``champollion_utils``
  holds the state published on 2026-12-22: ``master`` at v0.4.3, v0.5.0 tagged on ``dev`` only.
  ``champollion_pipeline`` holds the v1.0.0 commit (``pixi.toml``, ``pixi.lock``, ``pyproject.toml``
  and ``scripts/check_update_history.sh`` of the real v1.0.0 tag) on branch ``release`` and, on
  branch ``candidate``, the later commit: this working tree's files (without ``external/``, the
  bulky ``reference_data/``, ``docs/`` and ``tests/``) with the later submodule gitlinks.
* ``install/champollion_pipeline`` and its sibling ``install/champollion_utils``: the user's
  v1.0.0 install, in the state ``pixi run install-all`` leaves (the four packages ``pip install -e``).
* ``env/``: the fake pixi environment (see tests/upgrade_fakes.py).

GitHub URLs are rewritten to the local origins by ``url.<path>.insteadOf`` in a private git config.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAKES = Path(__file__).resolve().parent / "upgrade_fakes.py"
RELEASE_TAG = "v1.0.0"
RELEASE_FILES = ("pixi.toml", "pixi.lock", "pyproject.toml", "scripts/check_update_history.sh", ".gitmodules")
CANDIDATE_SKIP = ("external/", "reference_data/", "docs/", "tests/")
GITHUB = "https://github.com/neurospin/"
SUBMODULES = {"champollion": "external/champollion_V1", "cortical_tiles": "external/cortical_tiles"}

PROBE = textwrap.dedent(
    """
    import importlib.metadata, importlib.util, json, site, sys
    site.addsitedir(sys.argv[1])
    out = {"modules": {}, "dists": {}}
    for module in ("champollion_pipeline", "champollion_utils", "champollion", "cortical_tiles"):
        spec = importlib.util.find_spec(module)
        out["modules"][module] = spec.origin if spec else None
    for dist in ("champollion-pipeline", "champollion-utils"):
        try:
            out["dists"][dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            out["dists"][dist] = None
    print(json.dumps(out))
    """
)


@dataclass
class UpgradedInstall:
    """What the tests inspect after the simulated upgrade."""

    install: Path
    update_output: str
    modules: dict[str, str | None]
    dists: dict[str, str | None]
    later_gitlinks: dict[str, str]


def _run(cmd: list[str], cwd: Path, env: dict[str, str]) -> str:
    result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=300, check=False)
    if result.returncode != 0:
        raise AssertionError(f"{' '.join(cmd)} failed ({result.returncode}):\n{result.stdout}\n{result.stderr}")
    return result.stdout


def _environment(root: Path) -> dict[str, str]:
    """Process environment: private git config and HOME, fake tools first on PATH."""
    bin_dir = root / "bin"
    bin_dir.mkdir()
    shims = {
        "pixi": f'exec "{sys.executable}" "{FAKES}" pixi "$@"\n',
        "pip": f'exec "{sys.executable}" "{FAKES}" pip "$@"\n',
        "pip3": f'exec "{sys.executable}" "{FAKES}" pip "$@"\n',
        "python": (
            'if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then shift 2; '
            f'exec "{sys.executable}" "{FAKES}" pip "$@"; fi\nexec "{sys.executable}" "$@"\n'
        ),
    }
    for name, body in shims.items():
        shim = bin_dir / name
        shim.write_text("#!/bin/sh\n" + body)
        shim.chmod(0o755)
    home = root / "home"
    home.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith(("GIT_", "PIXI_", "CONDA_"))}
    env.update(
        HOME=str(home),
        PATH=f"{bin_dir}{os.pathsep}{env.get('PATH', '')}",
        GIT_CONFIG_GLOBAL=str(home / ".gitconfig"),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_TERMINAL_PROMPT="0",
        FAKE_PIXI_ENV=str(root / "env"),
        FAKE_PIXI_GIT_MAP=str(root / "git-map.json"),
        FAKE_BIN=str(bin_dir),
    )
    return env


def _git_config(env: dict[str, str], origins: Path) -> None:
    settings = [
        ("user.name", "Upgrade Test"),
        ("user.email", "upgrade-test@example.invalid"),
        ("init.defaultBranch", "master"),
        ("protocol.file.allow", "always"),
        ("advice.detachedHead", "false"),
    ]
    for key, value in settings:
        _run(["git", "config", "--global", key, value], origins, env)
    for repo in ("champollion", "cortical_tiles", "champollion_utils", "champollion_pipeline"):
        for url in (f"{GITHUB}{repo}.git", f"{GITHUB}{repo}"):
            _run(["git", "config", "--global", "--add", f"url.{origins / repo}.insteadOf", url], origins, env)


def _commit_files(repo: Path, files: dict[str, str], message: str, env: dict[str, str]) -> str:
    for rel, text in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    _run(["git", "add", "-A"], repo, env)
    _run(["git", "commit", "--quiet", "-m", message], repo, env)
    return _run(["git", "rev-parse", "HEAD"], repo, env).strip()


def _submodule_origins(origins: Path, env: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Two commits per submodule origin; returns (v1.0.0 gitlinks, later gitlinks) by repo name."""
    released, later = {}, {}
    layouts = {
        "champollion": ("setup.cfg", "[metadata]\nname = champollion_V1\nversion = 0.0.1\n", "champollion"),
        "cortical_tiles": (
            "pyproject.toml",
            '[project]\nname = "cortical_tiles"\nversion = "0.0.1"\n',
            "cortical_tiles",
        ),
    }
    for repo, (meta_file, meta, package) in layouts.items():
        path = origins / repo
        _run(["git", "init", "--quiet", str(path)], origins, env)
        files = {meta_file: meta, f"{package}/__init__.py": 'RELEASE = "v1.0.0"\n'}
        released[repo] = _commit_files(path, files, "v1.0.0 pin", env)
        later[repo] = _commit_files(path, {f"{package}/__init__.py": 'RELEASE = "later"\n'}, "later pin", env)
    return released, later


def _utils_origin(origins: Path, env: dict[str, str]) -> None:
    """champollion_utils as published on 2026-12-22: master at v0.4.3, v0.5.0 on dev only."""
    path = origins / "champollion_utils"
    _run(["git", "init", "--quiet", str(path)], origins, env)
    for version, branch in (("0.4.3", "master"), ("0.5.0", "dev")):
        if branch == "dev":
            _run(["git", "checkout", "--quiet", "-b", "dev"], path, env)
        files = {
            "pyproject.toml": f'[project]\nname = "champollion-utils"\nversion = "{version}"\n',
            "src/champollion_utils/__init__.py": f'__version__ = "{version}"\n',
        }
        _commit_files(path, files, f"Release {version}", env)
        _run(["git", "tag", f"v{version}"], path, env)
    _run(["git", "checkout", "--quiet", "master"], path, env)


def _set_gitlinks(repo: Path, gitlinks: dict[str, str], env: dict[str, str]) -> None:
    for name, sha in gitlinks.items():
        _run(["git", "update-index", "--add", "--cacheinfo", f"160000,{sha},{SUBMODULES[name]}"], repo, env)


def _candidate_files() -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [rel for rel in listed if not rel.startswith(CANDIDATE_SKIP) and (PROJECT_ROOT / rel).is_file()]


def _pipeline_origin(origins: Path, gitlinks: tuple[dict[str, str], dict[str, str]], env: dict[str, str]) -> None:
    """Branch ``release``: the real v1.0.0 files; branch ``candidate``: this working tree's files."""
    path = origins / "champollion_pipeline"
    _run(["git", "init", "--quiet", "-b", "release", str(path)], origins, env)
    files = {rel: _run(["git", "show", f"{RELEASE_TAG}:{rel}"], PROJECT_ROOT, env) for rel in RELEASE_FILES}
    files["src/champollion_pipeline/__init__.py"] = ""
    for rel, text in files.items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(text)
    _run(["git", "add", "-A"], path, env)
    _set_gitlinks(path, gitlinks[0], env)
    _run(["git", "commit", "--quiet", "-m", "v1.0.0"], path, env)
    _run(["git", "tag", RELEASE_TAG], path, env)
    _run(["git", "checkout", "--quiet", "-b", "candidate"], path, env)
    _run(["git", "rm", "-r", "--quiet", "--cached", "."], path, env)
    for rel in files:
        (path / rel).unlink(missing_ok=True)
    for rel in _candidate_files():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / rel, path / rel)
    _run(["git", "add", "-A"], path, env)
    _set_gitlinks(path, gitlinks[1], env)
    _run(["git", "commit", "--quiet", "-m", "later commit"], path, env)
    _run(["git", "checkout", "--quiet", "release"], path, env)


def _v100_install(root: Path, env: dict[str, str]) -> Path:
    """Clone v1.0.0 and leave it as ``pixi run install-all`` does: the four packages pip-installed -e."""
    origins = root / "origins"
    install = root / "install" / "champollion_pipeline"
    install.parent.mkdir()
    _run(["git", "clone", "--quiet", "-b", "release", f"{GITHUB}champollion_pipeline.git", str(install)], root, env)
    _run(["git", "branch", "--quiet", "--set-upstream-to=origin/candidate"], install, env)
    _run(["git", "submodule", "update", "--init", "--quiet"], install, env)
    _run(
        ["git", "clone", "--quiet", str(origins / "champollion_utils"), str(install.parent / "champollion_utils")],
        root,
        env,
    )
    _run(["pixi", "install"], install, env)
    for source in ("external/cortical_tiles", "external/champollion_V1", "../champollion_utils", "."):
        _run(["pip", "install", "-e", source, "--no-deps", "--no-build-isolation"], install, env)
    return install


def build_upgraded_install(root: Path) -> UpgradedInstall:
    """Simulate install-all at v1.0.0, then v1.0.0's ``pixi run update``, then one more ``pixi run``."""
    env = _environment(root)
    origins = root / "origins"
    origins.mkdir()
    _git_config(env, origins)
    gitlinks = _submodule_origins(origins, env)
    _utils_origin(origins, env)
    _pipeline_origin(origins, gitlinks, env)
    (root / "git-map.json").write_text(json.dumps({name: str(origins / name) for name in os.listdir(origins)}))
    install = _v100_install(root, env)
    update = subprocess.run(
        ["pixi", "run", "update"], cwd=install, env=env, capture_output=True, text=True, timeout=300, check=False
    )
    update_output = update.stdout + update.stderr
    if update.returncode != 0:
        raise AssertionError(f"v1.0.0 pixi run update failed ({update.returncode}):\n{update_output}")
    _run(["pixi", "run", "true"], install, env)
    probe = json.loads(_run([sys.executable, "-I", "-S", "-c", PROBE, str(root / "env" / "site")], install, env))
    return UpgradedInstall(install, update_output, probe["modules"], probe["dists"], gitlinks[1])
