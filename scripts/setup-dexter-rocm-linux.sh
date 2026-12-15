#!/usr/bin/env bash
# Setup self-hosted Dexter-1-0.8B server on Linux with AMD ROCm (e.g. RX 7900 XTX / gfx1100).
# PyTorch HIP uses native SDPA attention fallback automatically (no flash-attn2 required).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERVER_DIR="${REPO_ROOT}/dexter-server/server"

ROCM_INDEX="${ROCM_INDEX:-https://download.pytorch.org/whl/rocm6.2}"
DEXTER_DTYPE="${DEXTER_DTYPE:-bf16}"
DEXTER_QUANTIZE="${DEXTER_QUANTIZE:-none}"

echo "==> Setting up Dexter-1-0.8B server for AMD ROCm Linux (${ROCM_INDEX}, dtype=${DEXTER_DTYPE}, quantize=${DEXTER_QUANTIZE})"
cd "${SERVER_DIR}"

uv venv --python 3.12
uv pip install --index-strategy unsafe-best-match \
    --extra-index-url "${ROCM_INDEX}" \
    torch torchvision
uv pip install --index-strategy unsafe-best-match \
    --extra-index-url "${ROCM_INDEX}" \
    -e . pytest pytest-asyncio

echo "==> Running synthetic Dexter GPU benchmark..."
.venv/bin/dexter-server bench --synthetic --device auto --dtype "${DEXTER_DTYPE}" --quantize "${DEXTER_QUANTIZE}" --runs 20 --warmup 5

echo ""
echo "Start Dexter server on AMD ROCm GPU:"
echo "  ${SERVER_DIR}/.venv/bin/dexter-server serve --host 127.0.0.1 --port 8770 --device cuda:0 --dtype ${DEXTER_DTYPE} --quantize ${DEXTER_QUANTIZE}"
