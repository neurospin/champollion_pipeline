"""Stand-ins for ``pixi`` and ``pip`` used by the upgrade simulation (tests/upgrade_simulation.py).

Run as ``python upgrade_fakes.py pixi <args>`` or ``python upgrade_fakes.py pip <args>``; the
simulation puts shell shims named ``pixi``, ``pip``, ``pip3`` and ``python`` on ``PATH`` that call it.
Nothing here touches the network or a real environment: the "environment" is a directory
(``FAKE_PIXI_ENV``) holding a ``site`` directory of ``.dist-info`` folders and ``.pth`` files.

The fake models the pixi behaviour seen on rosette on 2026-12-22 (DEF-INSTALL-BDRABCZUK-3EB49A40DA04):

* every ``pixi run`` / ``pixi install`` first syncs the environment with ``pixi.lock`` when the
  lock changed since the last sync: a PyPI distribution the lock's ``default`` environment does not
  list is removed (the editables ``pip install -e`` put there go), and each PyPI entry the lock lists
  is installed (a local path entry as an editable, a mapped git entry from its fixture repository);
* then it sources the ``[activation]`` scripts of the default environment and runs the task, from
  the ``pixi.toml`` read at start (feature tasks before ``[tasks]``, ``depends-on`` first), with bash.

Environment variables: ``FAKE_PIXI_ENV`` (environment directory), ``FAKE_PIXI_GIT_MAP`` (JSON file:
repository name -> local origin path), ``FAKE_BIN`` (directory of the shims), ``FAKE_REAL_PYTHON``.
"""

from __future__ import annotations

import configparser
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tomllib

ENV_NAME = "default"
PLATFORM = "linux-64"


def canonical(name: str) -> str:
    """PEP 503 normalised distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _site() -> Path:
    site = Path(os.environ["FAKE_PIXI_ENV"]) / "site"
    site.mkdir(parents=True, exist_ok=True)
    return site


def source_metadata(path: Path) -> tuple[str, str]:
    """(name, version) of a source tree, from pyproject.toml, then setup.cfg."""
    pyproject = path / "pyproject.toml"
    if pyproject.is_file():
        project = tomllib.loads(pyproject.read_text()).get("project", {})
        if "name" in project:
            return project["name"], str(project.get("version", "0+unknown"))
    setup_cfg = path / "setup.cfg"
    if setup_cfg.is_file():
        parser = configparser.ConfigParser()
        parser.read(setup_cfg)
        if parser.has_option("metadata", "name"):
            return parser.get("metadata", "name"), parser.get("metadata", "version", fallback="0+unknown")
    raise SystemExit(f"fake pip: no project metadata in {path}")


def remove_dist(name: str) -> None:
    """Remove a distribution (its dist-info folder and its .pth file) from the site directory."""
    site = _site()
    for info in site.glob("*.dist-info"):
        meta = (info / "METADATA").read_text()
        found = re.search(r"^Name: (.+)$", meta, re.MULTILINE)
        if found and canonical(found.group(1)) == canonical(name):
            pth = info / "fake_pth"
            if pth.is_file():
                (site / pth.read_text().strip()).unlink(missing_ok=True)
            shutil.rmtree(info)


def record_dist(name: str, version: str, installer: str, source: Path | None = None) -> None:
    """Write a distribution into the site directory, editable from ``source`` when given."""
    remove_dist(name)
    site = _site()
    info = site / f"{canonical(name).replace('-', '_')}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (info / "INSTALLER").write_text(installer + "\n")
    if source is not None:
        root = source / "src" if (source / "src").is_dir() else source
        pth_name = f"__editable__.{canonical(name)}.pth"
        (site / pth_name).write_text(f"{root.resolve()}\n")
        (info / "fake_pth").write_text(pth_name + "\n")


def installed_names() -> list[str]:
    names = []
    for info in _site().glob("*.dist-info"):
        found = re.search(r"^Name: (.+)$", (info / "METADATA").read_text(), re.MULTILINE)
        if found:
            names.append(found.group(1))
    return names


# ── pip ──────────────────────────────────────────────────────────────────────


def pip_main(args: list[str]) -> int:
    """``pip install [-e] <path>...`` and ``pip uninstall [-y] <name>...``; other commands are refused."""
    if not args:
        return 2
    command, rest = args[0], args[1:]
    if command == "install":
        paths = [arg for arg in rest if not arg.startswith("-")]
        for raw in paths:
            source = Path(raw).resolve()
            name, version = source_metadata(source)
            record_dist(name, version, "pip", source)
            print(f"Successfully installed {name}-{version}")
        return 0
    if command == "uninstall":
        for name in (arg for arg in rest if not arg.startswith("-")):
            remove_dist(name)
        return 0
    print(f"fake pip: unsupported command {command!r}", file=sys.stderr)
    return 2


# ── pixi.lock ────────────────────────────────────────────────────────────────


def lock_env_pypi(lock_text: str) -> list[str]:
    """PyPI locations the lock lists for the default environment on linux-64."""
    locations: list[str] = []
    in_envs = in_env = in_platform = False
    for line in lock_text.splitlines():
        if not line.startswith(" "):
            in_envs = line.startswith("environments:")
            in_env = in_platform = False
            continue
        if in_envs and re.match(r"^  \S", line):
            in_env = line.strip() == f"{ENV_NAME}:"
            in_platform = False
        elif in_env and re.match(r"^      \S.*:$", line):
            in_platform = line.strip() == f"{PLATFORM}:"
        elif in_env and in_platform and line.startswith("      - pypi: "):
            locations.append(line.split("pypi: ", 1)[1].strip())
    return locations


def lock_pypi_metadata(lock_text: str) -> dict[str, tuple[str, str]]:
    """location -> (name, version) from the lock's top-level ``packages`` list."""
    metadata: dict[str, tuple[str, str]] = {}
    current = None
    fields: dict[str, str] = {}
    for line in [*lock_text.splitlines(), "- end"]:
        if line.startswith("- "):
            if current is not None and "name" in fields:
                metadata[current] = (fields["name"], fields.get("version", "0+unknown"))
            current = line.split("pypi: ", 1)[1].strip() if line.startswith("- pypi: ") else None
            fields = {}
        elif current is not None:
            found = re.match(r"^  (name|version): (.+)$", line)
            if found:
                fields[found.group(1)] = found.group(2).strip().strip("'\"")
    return metadata


def _has_commit(checkout: Path, rev: str) -> bool:
    """True when ``rev`` names a commit of the repository at ``checkout``."""
    probe = ["git", "-C", str(checkout), "cat-file", "-e", f"{rev}^{{commit}}"]
    return subprocess.run(probe, capture_output=True, check=False).returncode == 0


def _git_source(location: str, env_dir: Path) -> Path | None:
    """Check out a ``git+`` lock entry from its mapped fixture repository; None when unmapped.

    The lock's ``#<commit>`` fragment names a commit of the real repository, which the fixture
    repository does not hold (its commits are made at test time). The fragment is used when the
    fixture holds it; otherwise the entry's ``tag=``/``rev=``/``branch=`` query names the revision,
    as the fixture recreates the real tags and branches.
    """
    map_file = os.environ.get("FAKE_PIXI_GIT_MAP")
    git_map = json.loads(Path(map_file).read_text()) if map_file else {}
    url = location[len("git+") :]
    base, _, fragment = url.partition("#")
    repo_url, _, query = base.partition("?")
    repo = repo_url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    if repo not in git_map:
        return None
    query_rev = re.sub(r"^(rev|tag|branch)=", "", query)
    checkout = env_dir / "git" / repo
    shutil.rmtree(checkout, ignore_errors=True)
    subprocess.run(["git", "clone", "--quiet", git_map[repo], str(checkout)], check=True)
    rev = fragment if fragment and _has_commit(checkout, fragment) else (query_rev or fragment or "HEAD")
    subprocess.run(["git", "-C", str(checkout), "checkout", "--quiet", rev], check=True)
    return checkout


def _install_lock_entry(location: str, metadata: dict[str, tuple[str, str]], root: Path, env_dir: Path) -> str:
    """Install one PyPI lock entry; returns its distribution name."""
    source = None
    if location.startswith((".", "/", "file://")):
        source = (root / location.removeprefix("file://")).resolve()
    elif location.startswith("git+"):
        source = _git_source(location, env_dir)
    if source is not None:
        name, version = source_metadata(source)
    else:
        name, version = metadata.get(location, (location.rsplit("/", 1)[-1], "0+unknown"))
    record_dist(name, version, "pixi", source)
    return name


def sync_environment(root: Path) -> None:
    """Make the PyPI part of the environment match pixi.lock when the lock changed since the last sync."""
    env_dir = Path(os.environ["FAKE_PIXI_ENV"])
    lock_text = (root / "pixi.lock").read_text()
    digest = hashlib.sha256(lock_text.encode()).hexdigest()
    stamp = env_dir / "lock.sha256"
    if stamp.is_file() and stamp.read_text().strip() == digest:
        return
    metadata = lock_pypi_metadata(lock_text)
    locked = {canonical(_install_lock_entry(loc, metadata, root, env_dir)) for loc in lock_env_pypi(lock_text)}
    for name in installed_names():
        if canonical(name) not in locked:
            remove_dist(name)
    stamp.write_text(digest + "\n")


# ── pixi.toml tasks ──────────────────────────────────────────────────────────


def env_features(config: dict) -> list[str]:
    spec = config.get("environments", {}).get(ENV_NAME, {})
    return list(spec.get("features", [])) if isinstance(spec, dict) else list(spec)


def activation_prelude(config: dict) -> str:
    """Shell lines that apply the default environment's activation env and scripts, in pixi's order."""
    tables = [config.get("activation", {})]
    tables += [config.get("feature", {}).get(name, {}).get("activation", {}) for name in env_features(config)]
    lines = []
    for table in tables:
        for key, value in (table.get("env") or {}).items():
            lines.append(f'export {key}="{value}"')
        for script in table.get("scripts") or []:
            lines.append(f'. "{script}" || exit $?')
    return "\n".join(lines)


def lookup_task(config: dict, name: str):
    for feature in env_features(config):
        tasks = config.get("feature", {}).get(feature, {}).get("tasks", {})
        if name in tasks:
            return tasks[name]
    return config.get("tasks", {}).get(name)


def run_task(config: dict, root: Path, name: str, extra: list[str], done: set[str]) -> int:
    task = lookup_task(config, name)
    if task is None:
        command, task_env = " ".join(_quote(arg) for arg in [name, *extra]), {}
    else:
        if name in done:
            return 0
        done.add(name)
        task = task if isinstance(task, dict) else {"cmd": task}
        for dep in task.get("depends-on", []) or []:
            code = run_task(config, root, dep["task"] if isinstance(dep, dict) else dep, [], done)
            if code:
                return code
        command = task.get("cmd", "") or "true"
        command = " ".join(command) if isinstance(command, list) else command
        command = " ".join([command, *(_quote(arg) for arg in extra)])
        task_env = {key: str(value) for key, value in (task.get("env") or {}).items()}
    script = activation_prelude(config) + "\n" + command
    return subprocess.run(["bash", "-c", script], cwd=root, env={**os.environ, **task_env}, check=False).returncode


def _quote(arg: str) -> str:
    return "'" + arg.replace("'", "'\\''") + "'"


def find_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "pixi.toml").is_file():
            return candidate
    raise SystemExit("fake pixi: no pixi.toml found")


def pixi_main(args: list[str]) -> int:
    root = find_root(Path.cwd())
    config = tomllib.loads((root / "pixi.toml").read_text())
    if args[:1] == ["install"]:
        sync_environment(root)
        return 0
    if args[:1] != ["run"] or len(args) < 2:
        print(f"fake pixi: unsupported arguments {args!r}", file=sys.stderr)
        return 2
    sync_environment(root)
    return run_task(config, root, args[1], args[2:], set())


def main(argv: list[str]) -> int:
    tool, args = argv[1], argv[2:]
    if tool == "pip":
        return pip_main(args)
    if tool == "pixi":
        return pixi_main(args)
    raise SystemExit(f"upgrade_fakes: unknown tool {tool!r}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
