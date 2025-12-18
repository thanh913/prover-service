"""Modal prover service: vLLM with GPU snapshots for fast cold starts."""

import os
import socket
import subprocess

import modal

# ---------------------------------------------------------------------------
# Configuration (from scripts/deploy.sh)
# ---------------------------------------------------------------------------

MODEL_NAME = os.environ["MODEL_NAME"]
MAX_MODEL_LEN = os.environ["MAX_MODEL_LEN"]
TENSOR_PARALLEL = os.environ["TENSOR_PARALLEL"]
GPU_MEMORY_UTILIZATION = os.environ["GPU_MEMORY_UTILIZATION"]
MAX_NUM_SEQS = os.environ["MAX_NUM_SEQS"]
VLLM_PORT = int(os.environ["VLLM_PORT"])

GPU_TYPE = os.environ["GPU_TYPE"]
GPU_COUNT = int(os.environ["GPU_COUNT"])
MIN_CONTAINERS = int(os.environ["MIN_CONTAINERS"])
MAX_CONTAINERS = int(os.environ["MAX_CONTAINERS"])
SCALEDOWN_WINDOW = int(os.environ["SCALEDOWN_WINDOW"])
MAX_CONCURRENT_INPUTS = int(os.environ["MAX_CONCURRENT_INPUTS"])
CONTAINER_TIMEOUT = int(os.environ["CONTAINER_TIMEOUT"])
STARTUP_TIMEOUT = int(os.environ["STARTUP_TIMEOUT"])

# ---------------------------------------------------------------------------
# Modal App
# ---------------------------------------------------------------------------

app = modal.App("prover-service")

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .pip_install(
        "vllm==0.11.2",
        "huggingface-hub>=0.25.0",
        "flashinfer-python==0.5.2",
        "requests",
    )
    .env({
        "HF_HUB_DISABLE_XET": "1",
        "VLLM_SERVER_DEV_MODE": "1",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
        "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC": "0",
        "TORCH_NCCL_ENABLE_MONITORING": "0",
        "NCCL_DEBUG": "ERROR",
        "MODEL_NAME": MODEL_NAME,
        "MAX_MODEL_LEN": MAX_MODEL_LEN,
        "TENSOR_PARALLEL": TENSOR_PARALLEL,
        "GPU_MEMORY_UTILIZATION": GPU_MEMORY_UTILIZATION,
        "MAX_NUM_SEQS": MAX_NUM_SEQS,
        "VLLM_PORT": str(VLLM_PORT),
        "GPU_TYPE": GPU_TYPE,
        "GPU_COUNT": str(GPU_COUNT),
        "MIN_CONTAINERS": str(MIN_CONTAINERS),
        "MAX_CONTAINERS": str(MAX_CONTAINERS),
        "SCALEDOWN_WINDOW": str(SCALEDOWN_WINDOW),
        "MAX_CONCURRENT_INPUTS": str(MAX_CONCURRENT_INPUTS),
        "CONTAINER_TIMEOUT": str(CONTAINER_TIMEOUT),
        "STARTUP_TIMEOUT": str(STARTUP_TIMEOUT),
    })
)

hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

with vllm_image.imports():
    import requests


def wait_ready(proc: subprocess.Popen):
    while True:
        try:
            socket.create_connection(("localhost", VLLM_PORT), timeout=1).close()
            return
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with {proc.returncode}")


@app.cls(
    image=vllm_image,
    gpu=f"{GPU_TYPE}:{GPU_COUNT}",
    min_containers=MIN_CONTAINERS,
    max_containers=MAX_CONTAINERS,
    scaledown_window=SCALEDOWN_WINDOW,
    timeout=CONTAINER_TIMEOUT,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=MAX_CONCURRENT_INPUTS)
class Prover:
    @modal.enter(snap=True)
    def start(self):
        cmd = [
            "vllm", "serve", MODEL_NAME,
            "--host", "0.0.0.0",
            "--port", str(VLLM_PORT),
            "--tensor-parallel-size", TENSOR_PARALLEL,
            "--max-model-len", MAX_MODEL_LEN,
            "--trust-remote-code",
            "--gpu-memory-utilization", GPU_MEMORY_UTILIZATION,
            "--enable-sleep-mode",
            "--max-num-seqs", MAX_NUM_SEQS,
        ]
        self.vllm_proc = subprocess.Popen(cmd)
        wait_ready(self.vllm_proc)

        # Warmup and sleep for snapshot
        payload = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1}
        for _ in range(2):
            requests.post(f"http://localhost:{VLLM_PORT}/v1/chat/completions", json=payload, timeout=300).raise_for_status()
        requests.post(f"http://localhost:{VLLM_PORT}/sleep?level=1").raise_for_status()

    @modal.enter(snap=False)
    def restore(self):
        requests.post(f"http://localhost:{VLLM_PORT}/wake_up").raise_for_status()
        wait_ready(self.vllm_proc)

    @modal.web_server(port=VLLM_PORT, startup_timeout=STARTUP_TIMEOUT)
    def serve(self):
        pass

    @modal.exit()
    def stop(self):
        self.vllm_proc.terminate()
