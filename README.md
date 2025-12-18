# Modal Prover Service

vLLM prover on Modal with GPU memory snapshots for fast cold starts (~5s).

## Setup

```bash
uv run modal setup                    # Auth (first time)
./scripts/setup.sh <HF_TOKEN>         # Create HF secret
./scripts/deploy.sh                   # Deploy
```

## Configuration

Edit `scripts/deploy.sh`:

```bash
# Model
MODEL_NAME="deepseek-ai/DeepSeek-Prover-V2-7B"
MAX_MODEL_LEN=40000
TENSOR_PARALLEL=1
GPU_MEMORY_UTILIZATION=0.95
MAX_NUM_SEQS=8

# GPU
GPU_TYPE="B200"
GPU_COUNT=1

# Autoscaling
MIN_CONTAINERS=0
MAX_CONTAINERS=10
SCALEDOWN_WINDOW=100
MAX_CONCURRENT_INPUTS=32

# Timeouts
CONTAINER_TIMEOUT=600
STARTUP_TIMEOUT=600
```

## Usage

OpenAI-compatible API:

```bash
export PROVER_BASE_URL=https://<workspace>--prover-service-prover-serve.modal.run/v1

curl $PROVER_BASE_URL/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "deepseek-ai/DeepSeek-Prover-V2-7B", "messages": [{"role": "user", "content": "Hi"}]}'
```

## Notes

- First deploy creates a GPU snapshot (~3 min), subsequent cold starts restore in ~5s
- Delete volumes from Modal dashboard before redeploying if you change the model
