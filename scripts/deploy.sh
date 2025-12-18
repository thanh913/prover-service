#!/usr/bin/env bash
set -euo pipefail

# Model
export MODEL_NAME="deepseek-ai/DeepSeek-Prover-V2-7B"
export MAX_MODEL_LEN=40000
export TENSOR_PARALLEL=1
export GPU_MEMORY_UTILIZATION=0.95
export MAX_NUM_SEQS=40

# GPU
export GPU_TYPE="B200"
export GPU_COUNT=1

# Autoscaling
export MIN_CONTAINERS=0
export MAX_CONTAINERS=10
export SCALEDOWN_WINDOW=100
export MAX_CONCURRENT_INPUTS=60

# Timeouts
export CONTAINER_TIMEOUT=600
export STARTUP_TIMEOUT=600

# Server
export VLLM_PORT=8000

cd "$(dirname "${BASH_SOURCE[0]}")/.."
echo "Deploying $MODEL_NAME on $GPU_TYPE:$GPU_COUNT"
uv run modal deploy app.py
