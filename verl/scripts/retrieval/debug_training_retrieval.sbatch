#!/bin/bash
#SBATCH --job-name=debug_train_retr
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:30:00
#SBATCH --output=logs_retr/debug_train_%j.out
#SBATCH --error=logs_retr/debug_train_%j.err

##############################
# CONFIGURATION
##############################

# BEIR Dataset Configuration
BEIR_DATASET="msmarco"
BEIR_DIR="/home/scur1900/scratch_shared/${BEIR_DATASET}"
QUERY_IDS="5576 3620 2481 7884"  # Leave empty to test first 5 queries

# Retriever Configuration
RETRIEVER_TYPE="faiss"  # Options: "faiss" or "bm25"
EMBEDDING_MODEL="Qwen/Qwen3-Embedding-0.6B"
K=20  # Number of documents to retrieve
NPROBE=16  # FAISS nprobe parameter (use 16 to match training)

# FAISS paths
FAISS_INDEX="${BEIR_DIR}/faiss/faiss_index.faiss"
FAISS_ID_MAPPING="${BEIR_DIR}/faiss/id_mapping.pkl"

# BM25 paths (if using BM25)
BM25_INDEX="${BEIR_DIR}/bm25_index/index"
BM25_ID_MAPPING="${BEIR_DIR}/bm25_index/id_mapping.pkl"

##############################
# ENVIRONMENT SETUP
##############################
module purge
module load 2023
module load Anaconda3/2023.07-2

eval "$(conda shell.bash hook)"
conda activate verlenv

export DEBUG_LOG=0

# Set working directory
WORK_DIR="/gpfs/home4/scur1900/darling_lukas"
cd ${WORK_DIR}
export PYTHONPATH="${WORK_DIR}/verl:${PYTHONPATH:-}"

echo "========================================="
echo "DEBUG: Training Retrieval Pipeline Test"
echo "========================================="
echo "Dataset: ${BEIR_DATASET}"
echo "Retriever: ${RETRIEVER_TYPE}"
echo "Query IDs: ${QUERY_IDS:-'first 5 queries'}"
echo "Top-K: ${K}"
echo "Nprobe: ${NPROBE}"
echo "========================================="

##############################
# BUILD COMMAND ARGUMENTS
##############################
CMD_ARGS=(
    "--beir-dataset" "${BEIR_DIR}"
    "--retriever-type" "${RETRIEVER_TYPE}"
    "--k" "${K}"
    "--device" "cuda"
)

# Add query IDs if specified
if [ -n "${QUERY_IDS}" ]; then
    CMD_ARGS+=("--query-ids" ${QUERY_IDS})
fi

# Add retriever-specific arguments
if [ "${RETRIEVER_TYPE}" = "faiss" ]; then
    CMD_ARGS+=(
        "--faiss-index" "${FAISS_INDEX}"
        "--faiss-id-mapping" "${FAISS_ID_MAPPING}"
        "--embedding-model" "${EMBEDDING_MODEL}"
        "--nprobe" "${NPROBE}"
    )
else
    CMD_ARGS+=(
        "--bm25-index" "${BM25_INDEX}"
        "--bm25-id-mapping" "${BM25_ID_MAPPING}"
    )
fi

##############################
# RUN DEBUG TEST
##############################
echo ""
echo "Running debug script..."
echo "Command: python verl/scripts/retrieval/debug_training_retrieval.py ${CMD_ARGS[@]}"
echo ""

python verl/scripts/retrieval/debug_training_retrieval.py "${CMD_ARGS[@]}"

EXIT_CODE=$?

echo ""
echo "========================================="
echo "Debug test completed with exit code: ${EXIT_CODE}"
echo "========================================="
echo ""
echo "Check the output above for:"
echo "  1. ID mapping type mismatches"
echo "  2. Documents showing as 'N/A'"
echo "  3. NDCG scores being 0.0"
echo "  4. Type differences between corpus and retrieved IDs"
echo "========================================="

exit ${EXIT_CODE}
