import os
import subprocess
import sys

from chandra.settings import settings


def main():
    """
    Start vLLM server. 
    - If running inside a container with GPU access, runs vLLM directly via Python.
    - If running on host with Docker, uses Docker container.
    
    Set environment variable CHANDRA_USE_DOCKER=1 to force Docker mode.
    """
    use_docker = os.environ.get("CHANDRA_USE_DOCKER", "0") == "1"
    
    if use_docker:
        # Docker mode - for running on host machine
        cmd = [
            "docker",
            "run",
            "--runtime",
            "nvidia",
            "--gpus",
            f"device={settings.VLLM_GPUS}",
            "-v",
            f"{os.path.expanduser('~')}/.cache/huggingface:/root/.cache/huggingface",
            "--env",
            "VLLM_ATTENTION_BACKEND=TORCH_SDPA",
            "-p",
            "8000:8000",
            "--ipc=host",
            "vllm/vllm-openai:latest",
            "--model",
            settings.MODEL_CHECKPOINT,
            "--no-enforce-eager",
            "--max-num-seqs",
            "32",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "32768",
            "--max_num_batched_tokens",
            "65536",
            "--gpu-memory-utilization",
            ".9",
            "--served-model-name",
            settings.VLLM_MODEL_NAME,
        ]
        print(f"Starting vLLM server with Docker: {' '.join(cmd)}")
    else:
        # Direct mode - for running inside a container or VM with GPU access
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", settings.MODEL_CHECKPOINT,
            "--max-num-seqs", "32",
            "--dtype", "bfloat16",
            "--max-model-len", "32768",
            "--max-num-batched-tokens", "65536",
            "--gpu-memory-utilization", "0.9",
            "--served-model-name", settings.VLLM_MODEL_NAME,
            "--host", "0.0.0.0",
            "--port", "8000",
        ]
        print(f"Starting vLLM server directly: {' '.join(cmd)}")

    try:
        # Use subprocess.run() which blocks and streams output automatically
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nShutting down vLLM server...")
        sys.exit(0)
    except subprocess.CalledProcessError as e:
        print(f"\nvLLM server exited with error code {e.returncode}")
        sys.exit(e.returncode)
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        if not use_docker:
            print("\nvLLM not installed. Install it with:")
            print("  pip install vllm")
        else:
            print("\nDocker not found. Run without Docker by unsetting CHANDRA_USE_DOCKER")
        sys.exit(1)


if __name__ == "__main__":
    main()
