#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

echo "[setup] repo root: ${ROOT}"
echo "[setup] python: $(python --version 2>&1)"

pip install -U pip

echo "[setup] installing PyTorch 2.4.0 (CUDA 12.4) ..."
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
  --index-url https://download.pytorch.org/whl/cu124

echo "[setup] installing VT-WAM package (editable) ..."
pip install -e .

echo "[setup] done."
