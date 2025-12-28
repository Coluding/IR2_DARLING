#!/bin/bash
#SBATCH --job-name=try_retriever
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:40:00
#SBATCH --output=logs/performance_fiqa_rewrite_quality_%j.out
#SBATCH --error=logs/performance_fiqa_rewrite_quality_%j.err

module purge
module load 2023
module load Anaconda3/2023.07-2

eval "$(conda shell.bash hook)"
conda activate verlenv_retrieval

export DEBUG_LOG=1

USER=lukas

CHECKPOINT_DIR=/home/scur1900/scratch_shared/merged_checkpoints
LOGDIR="/home/scur1900/logs/vllm_eval"

ACTOR_PATH=/home/scur1900/scratch_shared/merged_checkpoints/retrieval_rewrite_quality/msmarco_faiss_reranker+ndcg@k20_Llama-3.2-1B-Instruct_rewrite/global_step_1500/actor/
ACTOR_NAME=rewrite_quality

VLLM_LOG="$LOGDIR/vllm_eval_actor_${SLURM_JOB_ID}.log"
VLLM_PORT=8000
CONTAINER=/projects/2/managed_datasets/containers/vllm/vllm_25.09.sif

echo "Starting vLLM server for actor: $ACTOR_NAME..."
CUDA_VISIBLE_DEVICES=0 \
apptainer exec --nv -B $PWD $CONTAINER bash -lc "
  python3 -m vllm.entrypoints.openai.api_server \
    --model $ACTOR_PATH \
    --served-model-name $ACTOR_NAME \
    --dtype float16 \
    --gpu-memory-utilization 0.5
    --max-model-len 8192 \
    --port $VLLM_PORT \
    --host 0.0.0.0
" > "$VLLM_LOG" 2>&1 &

VLLM_PID=$!
for i in {1..120}; do
  STATUS=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:${VLLM_PORT}/health" || true)
  if [[ "$STATUS" == "200" ]]; then break; fi
  sleep 2
done

DATASET_PATH=${HOME}/scratch_shared/msmarco

python /home/scur1900/darling_${USER}/verl/scripts/retrieval/test_retrieval_system.py \
 --beir-dataset $DATASET_PATH \
 --retriever-type faiss --device cuda --embedding-model "Qwen/Qwen3-Embedding-0.6B" \
 --model-name $ACTOR_NAME \
 --use-vllm \
 --vllm-port $VLLM_PORT \
 --num-rewrites 5 \
 --faiss-index $DATASET_PATH/faiss/faiss_index.faiss \
 --faiss-id-mapping $DATASET_PATH/faiss/id_mapping.pkl \
 --split test
