#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNTIME_DIR="${SIMG_RUNTIME_DIR:-${REPO_ROOT}/.simg-runtime}"
ENV_PREFIX="${SIMG_ENV_PREFIX:-/home/${USER}/.cache/drugtoxagent-simg/env}"
UPSTREAM_COMMIT="8667245c122324fda44af1d4966a770b9da7d947"
SOURCE_DIR="${SIMG_REPO_DIR:-/home/${USER}/.cache/drugtoxagent-simg/upstream-${UPSTREAM_COMMIT:0:12}}"
CHECKPOINT_DIR="${SIMG_CHECKPOINT_DIR:-${RUNTIME_DIR}/checkpoints}"

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    echo "SIMG* environment not found. Run scripts/setup_simg_wsl.ps1 first." >&2
    exit 2
fi
if [[ ! -f "${SOURCE_DIR}/simg/models.py" ]]; then
    echo "SIMG source not found at ${SOURCE_DIR}. Run setup first." >&2
    exit 3
fi
if [[ ! -f "${CHECKPOINT_DIR}/lp_pred_model.ckpt" ]] || \
   [[ ! -f "${CHECKPOINT_DIR}/nbo_pred_model.ckpt" ]]; then
    echo "SIMG checkpoints not found at ${CHECKPOINT_DIR}. Run setup first." >&2
    exit 4
fi

export SIMG_REPO_DIR="${SOURCE_DIR}"
export SIMG_CHECKPOINT_DIR="${CHECKPOINT_DIR}"
export PYTHONPATH="${REPO_ROOT}:${SOURCE_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export SIMG_DEVICE="${SIMG_DEVICE:-auto}"
export SIMG_VERIFY_SOURCE="${SIMG_VERIFY_SOURCE:-1}"
export PYTHONDONTWRITEBYTECODE=1

exec "${ENV_PREFIX}/bin/python" -m uvicorn simg_worker.app:app \
    --host 127.0.0.1 \
    --port "${SIMG_PORT:-8765}"
