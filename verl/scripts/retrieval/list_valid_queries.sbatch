#!/bin/bash
#SBATCH --job-name=list_queries
#SBATCH --output=/home/scur1900/darling_lukas/logs_retr/list_queries_%j.out
#SBATCH --error=/home/scur1900/darling_lukas/logs_retr/list_queries_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# Configuration
DATASET="msmarco"  # Change to your dataset name (msmarco, fiqa, scifact, etc.)
BEIR_DATASET_PATH="/home/scur1900/scratch_shared/${DATASET}"
NUM_SAMPLES=100  # Number of sample queries to display
SHOW_DETAILS=true  # Set to false to hide query text and details

# Print configuration
echo "========================================="
echo "List Valid Query IDs"
echo "========================================="
echo "Dataset: ${DATASET}"
echo "Dataset path: ${BEIR_DATASET_PATH}"
echo "Number of samples: ${NUM_SAMPLES}"
echo "Show details: ${SHOW_DETAILS}"
echo "========================================="
echo ""

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate verlenv

# Build command
CMD="python verl/scripts/retrieval/list_valid_queries.py \
    --beir-dataset ${BEIR_DATASET_PATH} \
    --num-samples ${NUM_SAMPLES}"

# Add optional flags
if [ "${SHOW_DETAILS}" = true ]; then
    CMD="${CMD} --show-details"
fi

# Print and run command
echo "Running command:"
echo "${CMD}"
echo ""

${CMD}

EXIT_CODE=$?

echo ""
echo "========================================="
echo "Job completed with exit code: ${EXIT_CODE}"
echo "========================================="
echo ""
echo "CSV files created in: ${BEIR_DATASET_PATH}/query_info/"
echo "  - all_query_ids_train.csv (or all_query_ids_dev.csv)"
echo ""
echo "You can now use these query IDs for testing:"
echo "  sbatch verl/scripts/retrieval/test_query_retrieval.sbatch"
echo "========================================="

exit ${EXIT_CODE}
