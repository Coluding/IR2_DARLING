#!/bin/bash
#SBATCH --job-name=filter_dataset
#SBATCH --output=/home/scur1900/darling_lukas/logs_retr/filter_dataset_%j.out
#SBATCH --error=/home/scur1900/darling_lukas/logs_retr/filter_dataset_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8

# Configuration
DATASET="msmarco"  # Change to your dataset name (msmarco, fiqa, scifact, etc.)
BEIR_DATASET_PATH="/home/scur1900/scratch_shared/${DATASET}"
INDEX_TYPE="faiss"  # Options: "faiss" or "bm25"
OUTPUT_SUFFIX="_filtered"  # Suffix for filtered files
SPLITS="train dev"  # Which qrels splits to filter

# Index paths (adjust based on INDEX_TYPE)
if [ "${INDEX_TYPE}" = "faiss" ]; then
    ID_MAPPING_PATH="${BEIR_DATASET_PATH}/faiss/id_mapping.pkl"
    INDEX_PATH="${BEIR_DATASET_PATH}/faiss/faiss_index.faiss"
else
    ID_MAPPING_PATH="${BEIR_DATASET_PATH}/bm25_index/id_mapping.pkl"
    INDEX_PATH="${BEIR_DATASET_PATH}/bm25_index/index"
fi

# Print configuration
echo "========================================="
echo "Filter Dataset for Index"
echo "========================================="
echo "Dataset: ${DATASET}"
echo "Dataset path: ${BEIR_DATASET_PATH}"
echo "Index type: ${INDEX_TYPE}"
echo "ID mapping: ${ID_MAPPING_PATH}"
echo "Output suffix: ${OUTPUT_SUFFIX}"
echo "Splits to filter: ${SPLITS}"
echo "========================================="
echo ""

# Activate conda environment
module purge
module load 2023
module load Anaconda3/2023.07-2

eval "$(conda shell.bash hook)"
conda activate verlenv

# Build command
CMD="python verl/scripts/retrieval/filter_dataset_for_index.py \
    --beir-dataset ${BEIR_DATASET_PATH} \
    --index-type ${INDEX_TYPE} \
    --id-mapping ${ID_MAPPING_PATH} \
    --output-suffix ${OUTPUT_SUFFIX} \
    --splits ${SPLITS}"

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

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "✓ Filtered dataset files created successfully!"
    echo ""
    echo "Filtered files:"
    echo "  - ${BEIR_DATASET_PATH}/queries${OUTPUT_SUFFIX}.jsonl"
    for split in ${SPLITS}; do
        echo "  - ${BEIR_DATASET_PATH}/qrels/${split}${OUTPUT_SUFFIX}.tsv"
    done
    echo ""
    echo "To use in training, update your training script:"
    echo "  QUERIES_FILE=\"\${BEIR_DIR}/queries${OUTPUT_SUFFIX}.jsonl\""
    echo "  TRAIN_QRELS=\"\${BEIR_DIR}/qrels/train${OUTPUT_SUFFIX}.tsv\""
    echo "  DEV_QRELS=\"\${BEIR_DIR}/qrels/dev${OUTPUT_SUFFIX}.tsv\""
else
    echo "✗ Filtering failed with exit code: ${EXIT_CODE}"
    echo "Check the error log for details."
fi

echo "========================================="

exit ${EXIT_CODE}
