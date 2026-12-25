#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

export VTWAM_DATA_ROOT="${VTWAM_DATA_ROOT:-${ROOT}/data}"
export VTWAM_TEXT_EMBED_CACHE="${VTWAM_TEXT_EMBED_CACHE:-${VTWAM_DATA_ROOT}/text_embeds_cache}"
export VTWAM_ACTION_DIT_CKPT="${VTWAM_ACTION_DIT_CKPT:-${ROOT}/checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt}"
export VTWAM_TACTILE_VAE_CKPT="${VTWAM_TACTILE_VAE_CKPT:-${ROOT}/checkpoints/tactile_vae/tactilevae.pth}"
export VTWAM_TACTILE_NORMALIZER="${VTWAM_TACTILE_NORMALIZER:-${ROOT}/checkpoints/tactile_vae/tactilevae_normalizer.pth}"
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-${ROOT}/checkpoints}"
if [[ -n "${XDG_CACHE_HOME:-}" ]]; then
  CACHE_HOME="${XDG_CACHE_HOME}/vtwam"
else
  CACHE_HOME="${ROOT}/../.cache"
fi
export HF_HOME="${HF_HOME:-${CACHE_HOME}/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"

TASK="${VTWAM_TASK:-insert_plug}"

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  NPROC="$1"
  shift
else
  if command -v nvidia-smi &>/dev/null; then
    NPROC="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
  else
    NPROC=1
  fi
  [[ "${NPROC}" =~ ^[0-9]+$ ]] && [[ "${NPROC}" -ge 1 ]] || NPROC=1
fi

exec bash "${ROOT}/scripts/train_zero1.sh" "${NPROC}" \
  "task=${TASK}" \
  "$@"
