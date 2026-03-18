#!/usr/bin/env bash

set -euo pipefail

CONFIG_PATH="${1:-./configs/JEPA_pretraining.yaml}"
SEED="${2:-42}"
CHECKPOINT_PATH="${3:-}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${REPO_ROOT}"

export PYTHONPATH=.

COMMAND=(
    python ./scripts/train.py
    --seed "${SEED}"
    --config-path "${CONFIG_PATH}"
)

if [[ -n "${CHECKPOINT_PATH}" ]]; then
    COMMAND+=(
        --checkpoint-path "${CHECKPOINT_PATH}"
    )
fi

"${COMMAND[@]}"
