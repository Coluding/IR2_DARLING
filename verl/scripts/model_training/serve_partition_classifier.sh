#!/bin/bash
#SBATCH --job-name=SERVE_PART
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=30:00:00
#SBATCH --output=logs/serve_partition_%j.out
#SBATCH --error=logs/serve_partition_%j.err


set -eo pipefail

# Configuration from environment variables or defaults
CLASSIFIER_MODEL="${CLASSIFIER_MODEL:-/home/scur1900/models/dogtooth}"
VLLM_CLASSIFIER_PORT="${VLLM_CLASSIFIER_PORT:-8000}"
GPU_ID="${CLASSIFIER_GPU_ID:-0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"

echo "========================================="
echo "Starting Partition Classifier vLLM Server"
echo "========================================="
echo "Model: ${CLASSIFIER_MODEL}"
echo "Port: ${VLLM_CLASSIFIER_PORT}"
echo "GPU: ${GPU_ID}"
echo "Max Model Length: ${MAX_MODEL_LEN}"
echo "========================================="

# Set up environment
module purge
module load 2023
module load Anaconda3/2023.07-2

eval "$(conda shell.bash hook)"
conda activate verlenv_fixed

# Fix MKL threading layer incompatibility
export MKL_THREADING_LAYER=GNU
export MKL_SERVICE_FORCE_INTEL=1

# Set CUDA device
export CUDA_VISIBLE_DEVICES=${GPU_ID}

# Set up hostname for vLLM server
export VLLM_SERVER_HOSTNAME="${VLLM_SERVER_HOSTNAME:-127.0.0.1}"

echo "Starting vLLM classifier server using Apptainer..."
echo "Logs will be written to: vllm_classifier.log"

# Use Apptainer container for vLLM
# Note: ModernBERT is not supported with --task classify, so we serve it as embedding model
CONTAINER=/projects/2/managed_datasets/containers/vllm/vllm_25.09.sif

apptainer exec --nv -B $PWD $CONTAINER bash -lc "
    python3 -m vllm.entrypoints.openai.api_server \
        --model ${CLASSIFIER_MODEL} \
        --dtype float16 \
        --max-model-len ${MAX_MODEL_LEN} \
        --port ${VLLM_CLASSIFIER_PORT} \
        --host 0.0.0.0 \
        --task embedding \
        --served-model-name similarity_gpu_0
" 2>&1 | tee vllm_classifier.log
