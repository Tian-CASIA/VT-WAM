#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

TASK="${1:-insert_plug}"
MODEL="${2:-vtwam}"
SAMPLE="${3:-}"

ARGS=(--task "${TASK}" --model "${MODEL}")
if [[ "${SAMPLE}" == "--sample" || "${SAMPLE}" == "sample" ]]; then
  ARGS+=(--sample)
fi

export PYTHONPATH="${ROOT}/src"
exec python scripts/check_setup.py "${ARGS[@]}"
