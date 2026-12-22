# Installation

## Prerequisites

- [Pixi](https://pixi.sh/) package manager, version 0.80.0 or newer (`pixi.toml` declares `requires-pixi = ">=0.80.0"`). Check with `pixi --version`; upgrade an existing install with `pixi self-update`. Pixi older than 0.68 fails with `expected a string, found table` instead of a version message.
- Git
- [BrainVISA / Morphologist](https://brainvisa.info) — required for step 1 (sulcal graph extraction) only. If you already have Morphologist `.arg` graphs, you can skip that step.

## Setup

Clone the repository and install all dependencies:

```bash
mkdir Champollion && cd Champollion
git clone --recurse-submodules https://github.com/neurospin/champollion_pipeline.git
cd champollion_pipeline
pixi run install-all
```

`pixi install` (or the first `pixi run`) installs `champollion_pipeline`, `champollion_utils` v0.5.0 and the two submodule packages (`champollion_V1`, `cortical_tiles`), each in the environments that use it, with no further install command. `install-all` initializes the git submodules, reinstalls `champollion_V1` and `cortical_tiles` in editable mode, creates the `data/` directory, and runs the smoke tests and the install health check.

pixi installs `champollion_utils` v0.5.0 from its git tag. To work on a local copy, `pixi run install-utils` replaces it with the sibling clone `../champollion_utils` until the next pixi install of that environment.

To enter the managed environment interactively:

```bash
pixi shell
```

## Virtual-environment installation (pip)

For users who manage their own virtualenv, venv, or uv environment and prefer a standard pip workflow.

> **Note:** BrainVISA/Morphologist (pipeline step 1 — sulcal graph extraction) requires conda and **cannot be pip-installed**. If you need that step, use the pixi route above. The pip route covers steps 2–6 (cortical tiles, config, embeddings, combine, snapshots); step 4 (embeddings) additionally requires the `embeddings` extra.

Steps:

1. Clone the repository and initialize submodules.
2. Run `pip install -e .[embeddings]` to install the pipeline plus the torch/pandas dependencies step 4 needs. `champollion-utils` is resolved automatically from GitHub — no separate clone needed.
3. Install `external/cortical_tiles` in editable mode (needs the deprecated sklearn compatibility shim).
4. Optionally install `external/champollion_V1` in editable mode.

```bash
git clone --recurse-submodules https://github.com/neurospin/champollion_pipeline.git
cd champollion_pipeline
git submodule update --init

pip install -e .[embeddings]
pip install -e external/champollion_V1 --no-deps --no-build-isolation
SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True \
    pip install -e external/cortical_tiles --no-deps --no-build-isolation
```

## Diagnosing install problems

Run the health check at any time — no pixi env required:

```bash
pixi run check-install          # report current state
pixi run check-install-fix      # auto-fix stale editable installs
pixi run pre-update             # preview remote changes before pulling
```

Or with bare Python (useful when pixi itself fails):

```bash
python3 scripts/install_health.py --report
```

The script checks every editable install, every submodule, and prints a `CHAMPOLLION INSTALL REPORT` you can paste into a support ticket.

## Uninstallation

```bash
pixi run uninstall        # Remove installed packages and cloned repos
pixi run uninstall-all    # Also remove Pixi-managed dependencies
```

> **Warning:** `uninstall-all` removes the `data/` folder as well. Back up any data stored there first.

## Updating an existing install

```bash
pixi run update
```

`pixi run update` also updates `external/cortical_tiles` to its recorded commit and reinstalls it.

If you hit issues (submodule URL mismatch, missing `hatchling`, stale pixi tasks, etc.),
see the [migration manual](migration.md) for symptoms and fixes.
