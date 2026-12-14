#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNTIME_DIR="${SIMG_RUNTIME_DIR:-${REPO_ROOT}/.simg-runtime}"
ENV_PREFIX="${SIMG_ENV_PREFIX:-/home/${USER}/.cache/drugtoxagent-simg/env}"
UPSTREAM_COMMIT="8667245c122324fda44af1d4966a770b9da7d947"
SOURCE_DIR="${SIMG_SOURCE_DIR:-/home/${USER}/.cache/drugtoxagent-simg/upstream-${UPSTREAM_COMMIT:0:12}}"
CHECKPOINT_DIR="${SIMG_CHECKPOINT_DIR:-${RUNTIME_DIR}/checkpoints}"
REFERENCE_DIR="${SIMG_REFERENCE_DIR:-}"
LP_SHA256="F22B67623DB176C8B168796EA5F4FD4DF81884694397148AF7B6E9DCB0680A64"
NBO_SHA256="488B469502B6D8E7674ADA0998DDAAE1E6F977F4F651CF3F6CC6DF0F4D31DEF0"

mkdir -p "${RUNTIME_DIR}"
mkdir -p "$(dirname "${ENV_PREFIX}")"

if [[ ! -x "${ENV_PREFIX}/bin/python" ]]; then
    CONDA_BIN="${CONDA_EXE:-}"
    if [[ -z "${CONDA_BIN}" ]] && command -v conda >/dev/null 2>&1; then
        CONDA_BIN="$(command -v conda)"
    fi
    if [[ -z "${CONDA_BIN}" ]] && [[ -x "/home/${USER}/anaconda3/bin/conda" ]]; then
        CONDA_BIN="/home/${USER}/anaconda3/bin/conda"
    fi
    if [[ -z "${CONDA_BIN}" ]]; then
        echo "Conda is required. Install Miniforge or set CONDA_EXE." >&2
        exit 2
    fi
    "${CONDA_BIN}" create --prefix "${ENV_PREFIX}" python=3.10.20 pip=25.2 -y
fi

"${ENV_PREFIX}/bin/python" -m pip install -r "${REPO_ROOT}/simg_worker/requirements-wsl.lock.txt"

if [[ ! -d "${SOURCE_DIR}/.git" ]]; then
    git clone https://github.com/gomesgroup/simg.git "${SOURCE_DIR}"
fi
SOURCE_HEAD="$(git -C "${SOURCE_DIR}" rev-parse HEAD 2>/dev/null || true)"
if [[ "${SOURCE_HEAD,,}" != "${UPSTREAM_COMMIT,,}" ]]; then
    git -C "${SOURCE_DIR}" fetch origin "${UPSTREAM_COMMIT}" --depth 1
    git -C "${SOURCE_DIR}" checkout --detach "${UPSTREAM_COMMIT}"
fi

mkdir -p "${CHECKPOINT_DIR}"

copy_or_download_checkpoint() {
    local filename="$1"
    local destination="${CHECKPOINT_DIR}/${filename}"
    if [[ -n "${REFERENCE_DIR}" && -f "${REFERENCE_DIR}/simg/checkpoints/${filename}" ]]; then
        cp "${REFERENCE_DIR}/simg/checkpoints/${filename}" "${destination}"
        return
    fi
    if [[ ! -f "${destination}" ]]; then
        curl --fail --location --retry 3 \
            "https://huggingface.co/gomesgroup/simg/resolve/main/${filename}" \
            --output "${destination}"
    fi
}

copy_or_download_checkpoint "lp_pred_model.ckpt"
copy_or_download_checkpoint "nbo_pred_model.ckpt"

echo "${LP_SHA256}  ${CHECKPOINT_DIR}/lp_pred_model.ckpt" | sha256sum --check --status
echo "${NBO_SHA256}  ${CHECKPOINT_DIR}/nbo_pred_model.ckpt" | sha256sum --check --status

export PYTHONPATH="${REPO_ROOT}:${SOURCE_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export SIMG_REPO_DIR="${SOURCE_DIR}"
export SIMG_CHECKPOINT_DIR="${CHECKPOINT_DIR}"
export RUN_SIMG_REAL=1
export PYTHONDONTWRITEBYTECODE=1

"${ENV_PREFIX}/bin/python" -m pytest "${REPO_ROOT}/tests/simg_worker" -q

echo "SIMG* runtime ready: ${ENV_PREFIX}"
echo "SIMG source: ${SOURCE_DIR} @ ${UPSTREAM_COMMIT}"
echo "SIMG checkpoints: ${CHECKPOINT_DIR}"
