#!/usr/bin/env bash
# Print the key of the e2e env SIF (the pixi environment image, no pipeline code).
#
# Usage: scripts/e2e/env_key.sh [--sif-name] [ROOT]
#
# The key is the first 12 hex characters of a SHA-256 over the eight inputs that
# shape the environment, in this order: pixi.lock, E2E_PIXI_VERSION and
# E2E_PIXI_SHA256 (from scripts/e2e/e2e.env), the champollion-utils specifier of the
# [package.run-dependencies] table of pixi.toml, the
# champollion_V1 and cortical_tiles setup.py, cortical_tiles/info.py and
# .github/Dockerfile.base. Each input contributes `label NUL sha256(content) LF`.
# ROOT defaults to this script's repository. --sif-name prints E2E_ENV_SIF_NAME
# with {key12} filled in. Exit 0 key printed, 1 absent input or missing tool,
# 2 usage. Nothing is written anywhere.
set -euo pipefail

usage() {
    echo "usage: $0 [--sif-name] [ROOT]" >&2
    exit 2
}

SIF_NAME=0
ROOT=""
for arg in "$@"; do
    case "$arg" in
        --sif-name) SIF_NAME=1 ;;
        -*) usage ;;
        *)
            [ -z "$ROOT" ] || usage
            ROOT="$arg"
            ;;
    esac
done
if [ -z "$ROOT" ]; then
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
fi

if ! command -v python3 >/dev/null 2>&1 \
    || ! python3 -I -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    echo "env_key.sh: python3 >= 3.11 required" >&2
    exit 1
fi

ENV_FILE="$ROOT/scripts/e2e/e2e.env"
FILE_INPUTS=(
    external/champollion_V1/setup.py
    external/cortical_tiles/setup.py
    external/cortical_tiles/cortical_tiles/info.py
    .github/Dockerfile.base
)

# Value of one e2e.env setting, read in a subshell so nothing leaks into this shell.
read_setting() {
    (
        set +eu
        set -a
        # shellcheck source=/dev/null
        source "$ENV_FILE" >/dev/null 2>&1
        printf '%s' "${!1-}"
    )
}

# The version specifier of the one champollion-utils key of pixi.toml's [package.run-dependencies], stripped
# (a string value, or the version string of a table value); empty when none, several or no specifier string.
utils_specifier() {
    python3 -I - "$ROOT/pixi.toml" <<'PY'
import re
import sys
import tomllib

with open(sys.argv[1], "rb") as handle:
    run_dependencies = tomllib.load(handle).get("package", {}).get("run-dependencies", {})
matches = [
    value for name, value in run_dependencies.items() if re.sub(r"[-_.]+", "-", name).lower() == "champollion-utils"
]
if len(matches) == 1:
    value = matches[0]
    if isinstance(value, dict):
        value = value.get("version")
    if isinstance(value, str) and value.strip():
        sys.stdout.write(value.strip())
PY
}

missing=()
[ -f "$ROOT/pixi.lock" ] || missing+=("pixi.lock")
PIXI_VERSION=""
PIXI_SHA256=""
if [ -f "$ENV_FILE" ]; then
    PIXI_VERSION="$(read_setting E2E_PIXI_VERSION)"
    [ -n "$PIXI_VERSION" ] || missing+=("E2E_PIXI_VERSION")
    PIXI_SHA256="$(read_setting E2E_PIXI_SHA256)"
    [ -n "$PIXI_SHA256" ] || missing+=("E2E_PIXI_SHA256")
else
    missing+=("scripts/e2e/e2e.env")
fi
UTILS_PIN=""
if [ -f "$ROOT/pixi.toml" ]; then
    UTILS_PIN="$(utils_specifier)" || UTILS_PIN=""
    [ -n "$UTILS_PIN" ] || missing+=("champollion-utils")
else
    missing+=("pixi.toml")
fi
for rel in "${FILE_INPUTS[@]}"; do
    [ -f "$ROOT/$rel" ] || missing+=("$rel")
done
SIF_TEMPLATE=""
if [ "$SIF_NAME" = 1 ] && [ -f "$ENV_FILE" ]; then
    SIF_TEMPLATE="$(read_setting E2E_ENV_SIF_NAME)"
    [ -n "$SIF_TEMPLATE" ] || missing+=("E2E_ENV_SIF_NAME")
fi
if [ "${#missing[@]}" -ne 0 ]; then
    for label in "${missing[@]}"; do
        echo "env_key.sh: missing input: $label" >&2
    done
    exit 1
fi

digest_file() { sha256sum < "$1" | cut -d' ' -f1; }
digest_text() { printf '%s' "$1" | sha256sum | cut -d' ' -f1; }

KEY="$(
    {
        printf '%s\0%s\n' pixi.lock "$(digest_file "$ROOT/pixi.lock")"
        printf '%s\0%s\n' E2E_PIXI_VERSION "$(digest_text "$PIXI_VERSION")"
        printf '%s\0%s\n' E2E_PIXI_SHA256 "$(digest_text "$PIXI_SHA256")"
        printf '%s\0%s\n' champollion-utils "$(digest_text "$UTILS_PIN")"
        for rel in "${FILE_INPUTS[@]}"; do
            printf '%s\0%s\n' "$rel" "$(digest_file "$ROOT/$rel")"
        done
    } | sha256sum | cut -c1-12
)"

if [ "$SIF_NAME" = 1 ]; then
    echo "${SIF_TEMPLATE//\{key12\}/$KEY}"
else
    echo "$KEY"
fi
