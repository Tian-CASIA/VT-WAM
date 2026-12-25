#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export VTWAM_DATA_ROOT="${VTWAM_DATA_ROOT:-${ROOT}/data}"
export VTWAM_TEXT_EMBED_CACHE="${VTWAM_TEXT_EMBED_CACHE:-${VTWAM_DATA_ROOT}/text_embeds_cache}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${ROOT}/checkpoints}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8799}"

exec python deployment/serve_http.py --host "${HOST}" --port "${PORT}" "$@"
