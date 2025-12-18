#!/usr/bin/env bash
set -euo pipefail

HF_TOKEN="${1:-}"
if [[ -z "$HF_TOKEN" ]]; then
    echo "Usage: ./scripts/setup.sh <HF_TOKEN>"
    exit 1
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
uv run modal secret create huggingface-secret HF_TOKEN="$HF_TOKEN" --force
echo "Done. Run ./scripts/deploy.sh to deploy."
