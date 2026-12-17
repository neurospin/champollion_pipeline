# Migration Manual — Updating an Existing Champollion Install

This document covers known issues when updating `champollion_pipeline` from an older install.
The recommended update command is always:

```bash
pixi run update
```

If that fails, work through the issues below in order.

---

## Issue 1 — Submodule URL mismatch

**Symptom:** `pixi run update` (or `git submodule update`) fails or hangs on the
`champollion_V1` submodule. Your `.git/config` still references the old URL:

```
url = git@github.com:neurospin/champollion_V1.git   ← old, wrong
```

instead of the current one:

```
url = git@github.com:neurospin/champollion.git       ← correct
```

**Fix:**

```bash
git submodule sync
git submodule update --init --remote --rebase external/champollion_V1
```

`git submodule sync` re-reads the canonical URL from `.gitmodules` and patches
`.git/config`. Only needs to be done once per clone.

---

## Issue 2 — `hatchling` or `editables` missing from the pixi environment

**Symptom A:** During `pixi run install-all` or `pixi run update`, a pip install step
fails with:

```
ERROR: Could not build wheels ... No module named 'hatchling'
```

**Symptom B:** A subsequent failure (hatchling is present but `editables` is not):

```
ModuleNotFoundError: No module named 'editables'
```

Both happen because install tasks use `--no-build-isolation`, which expects the
build backend (`hatchling`) and its runtime dependencies (including `editables`)
to already be present in the environment. With isolation disabled, pip does not
install build-backend deps automatically.

**Fix for existing environments (one-time):**

```bash
pip install hatchling editables
```

**Permanent fix:** both packages are now in `pixi.toml` — `pixi run update`
will add them automatically once your repo is up to date.

---

## Issue 3 — Stale pixi task paths after script relocation

**Symptom:** `pixi run champollion-config` (or `pixi run embeddings`, `pixi run combine`)
fails with:

```
python3: can't open file '.../src/generate_champollion_config.py': [Errno 2] No such file or directory
```

**Cause:** A refactor moved pipeline scripts from `src/*.py` to
`src/champollion_pipeline/*.py`, but the pixi tasks were not updated at the same time.

**Fix:** `pixi run update` (patched in commit `c2846ce`).

**Workaround while unpatched:** call the console script directly inside `pixi shell`
(bypasses the stale pixi task):

```bash
pixi shell
champollion-config <cortical_tiles_path> --dataset <name>
```

---

## Issue 4 — `snapshot_download` crash with `--masks-version`

**Symptom:** Running embeddings with `--masks-version` fails with:

```
HuggingFace strategy failed: snapshot_download() got an unexpected keyword argument 'subfolder'
```

**Cause:** `snapshot_download()` does not accept a `subfolder` argument
(only `hf_hub_download()` does). The `--masks-version` feature incorrectly passed it.

**Fix:** `pixi run update` (patched in commit `31287de`).

---

## Issue 5 — Clone made before the public release (0.2.14 and older)

**Symptom:** `pixi run update` leaves `HEAD` unchanged, or asks for a GitHub username
and fails. `git merge-base HEAD origin/main` prints nothing.

**Cause:** The public history starts at `b4780ed` ("initial public release",
2026-07-15), and `origin/main` was rewritten then. A clone made before that date
(for example 0.2.14) shares no commit with it, so the update cannot merge. Such a
clone also keeps `submodule.external/champollion_V1.url =
https://github.com/neurospin/champollion_V1.git` in `.git/config`. That repository is
not publicly readable, so the recursive `git fetch` asks for a username and fails. The
old update task ends with `|| echo WARNING: champollion_utils update failed && pip
install ...`, which hides the failure. Releases from 0.2.36 on share history with
v1.0.0 and have the `check_update_history.sh` guard, so they do not have this problem.

**Fix (preferred):** make a fresh clone.

```bash
git clone --branch v1.0.0 <repository-url> champollion_pipeline
cd champollion_pipeline
pixi run install-all
```

**Fix (in place):** back up local changes first (the reset discards them).

```bash
git fetch origin
git reset --hard origin/main
git submodule sync --recursive
git submodule update --init --force
```

---

## Quick reference — full reset for a broken environment

If `pixi run update` itself is broken, run these steps manually:

```bash
# 1. Sync submodule URLs
git submodule sync

# 2. Pull latest pipeline code
git fetch && git checkout -- pixi.lock && git merge --no-edit -X theirs FETCH_HEAD

# 3. Update submodule
git submodule update --init --remote --rebase external/champollion_V1

# 4. Ensure build backend and its deps are present
pip install hatchling editables

# 5. Reinstall packages
pixi run reinstall-packages
```
