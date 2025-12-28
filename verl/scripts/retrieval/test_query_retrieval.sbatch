#!/bin/bash
#SBATCH --job-name=test_query_retr
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:30:00
#SBATCH --output=logs_retr/test_query_%j.out
#SBATCH --error=logs_retr/test_query_%j.err

##############################
# CONFIGURATION
##############################

# BEIR Dataset Configuration
BEIR_DATASET="msmarco"
BEIR_DIR="/home/scur1900/scratch_shared/${BEIR_DATASET}"
QUERY_IDS="5576 3620 2481 7884"

# Retriever Configuration
RETRIEVER_TYPE="faiss"  # Options: "faiss" or "bm25"
EMBEDDING_MODEL="Qwen/Qwen3-Embedding-0.6B"
K=20  # Number of documents to retrieve
NPROBE=8  # FAISS nprobe parameter

# FAISS paths
FAISS_INDEX="${BEIR_DIR}/faiss/faiss_index.faiss"
FAISS_ID_MAPPING="${BEIR_DIR}/faiss/id_mapping.pkl"

# BM25 paths (if using BM25)
BM25_INDEX="${BEIR_DIR}/bm25_index/index"
BM25_ID_MAPPING="${BEIR_DIR}/bm25_index/id_mapping.pkl"

# Display options
SHOW_DOC_TEXT=true  # Set to false to hide document text
SHOW_RELEVANCE=true  # Set to false to hide relevance information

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
echo "Query Retrieval Test"
echo "========================================="
echo "Dataset: ${BEIR_DATASET}"
echo "Retriever: ${RETRIEVER_TYPE}"
echo "Query IDs: ${QUERY_IDS}"
echo "Top-K: ${K}"
echo "========================================="

##############################
# BUILD COMMAND ARGUMENTS
##############################
CMD_ARGS=(
    "--beir-dataset" "${BEIR_DIR}"
    "--query-ids" ${QUERY_IDS}
    "--retriever-type" "${RETRIEVER_TYPE}"
    "--k" "${K}"
    "--device" "cuda"
)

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

# Add display options
if [ "${SHOW_DOC_TEXT}" = "false" ]; then
    CMD_ARGS+=("--no-show-doc-text")
fi

if [ "${SHOW_RELEVANCE}" = "false" ]; then
    CMD_ARGS+=("--no-show-relevance")
fi

##############################
# RUN TEST
##############################
python verl/scripts/retrieval/test_query_retrieval.py "${CMD_ARGS[@]}"

EXIT_CODE=$?

echo "========================================="
echo "Test completed with exit code: ${EXIT_CODE}"
echo "========================================="

exit ${EXIT_CODE}
