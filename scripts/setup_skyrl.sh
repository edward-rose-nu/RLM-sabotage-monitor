#!/usr/bin/env bash
# Fetch the pinned upstream checkout; never replace an existing checkout.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKYRL_DIR="${SKYRL_DIR:-$PROJECT_DIR/SkyRL}"
if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  printf 'Run bash scripts/setup_dev.sh first.\n' >&2
  exit 1
fi
COMMIT="$("$PROJECT_DIR/.venv/bin/python" -c \
  'import json, sys; print(json.load(open(sys.argv[1]))["reference_commit"])' \
  "$PROJECT_DIR/configs/skyrl-version.json")"
if [[ ! -e "$SKYRL_DIR" ]]; then
  git clone --no-checkout https://github.com/NovaSky-AI/SkyRL.git "$SKYRL_DIR"
  git -C "$SKYRL_DIR" checkout --detach "$COMMIT"
fi
if [[ "$(git -C "$SKYRL_DIR" rev-parse HEAD)" != "$COMMIT" ]]; then
  printf 'SkyRL version mismatch. Expected %s; existing checkout left untouched.\n' "$COMMIT" >&2
  exit 1
fi
printf 'SkyRL is at the pinned commit: %s\n' "$COMMIT"
