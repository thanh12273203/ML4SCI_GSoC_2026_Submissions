#!/usr/bin/env bash

set -euo pipefail

CONFIG_PATH="${1:-./configs/JEPA_pretraining.yaml}"
CHECKPOINT_PATH="${2:-./logs/jepa_pretraining/LLMJEPATransformer/best/pid30984_20260317-225159.pt}"
SEED="${3:-42}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${CHECKPOINT_PATH}" ]]; then
    echo "Usage: bash ./jobs/JEPA_evaluation.sh [config_path] <checkpoint_path> [seed]" >&2
    exit 1
fi

cd "${REPO_ROOT}"

export PYTHONPATH=.

python ./scripts/evaluate.py \
    --seed "${SEED}" \
    --config-path "${CONFIG_PATH}" \
    --model-path "${CHECKPOINT_PATH}"
