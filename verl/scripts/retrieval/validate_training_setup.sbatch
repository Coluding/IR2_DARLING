#!/bin/bash
#SBATCH --job-name=validate_setup
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/validate_training_setup_%j.out
#SBATCH --error=logs/validate_training_setup_%j.err

##############################
# CONFIGURATION
##############################
BEIR_DATASET=${1:-msmarco}

BEIR_DIR="/home/scur1900/scratch_shared/${BEIR_DATASET}"
FAISS_INDEX="${BEIR_DIR}/faiss/faiss_index.faiss"
FAISS_ID_MAPPING="${BEIR_DIR}/faiss/id_mapping.pkl"

##############################
# ENVIRONMENT SETUP
##############################
module purge
module load 2023
module load Anaconda3/2023.07-2

eval "$(conda shell.bash hook)"
conda activate verlenv

export MKL_THREADING_LAYER=GNU
export MKL_SERVICE_FORCE_INTEL=1

set -euo pipefail

WORK_DIR="/gpfs/home4/scur1900/darling_lukas"
cd ${WORK_DIR}
export PYTHONPATH="${WORK_DIR}/verl:${PYTHONPATH:-}"

echo "========== ENV INFO =========="
echo "Node: $(hostname)"
echo "Working Directory: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "BEIR Dataset: ${BEIR_DATASET}"
nvidia-smi
echo "=============================="

##############################
# RUN VALIDATION
##############################
echo ""
echo "========================================="
echo "Running Training Setup Validation"
echo "========================================="
echo "Dataset: ${BEIR_DIR}"
echo "FAISS Index: ${FAISS_INDEX}"
echo "ID Mapping: ${FAISS_ID_MAPPING}"
echo ""

python3 verl/scripts/retrieval/validate_training_setup.py \
    --beir-dataset "${BEIR_DIR}" \
    --faiss-index "${FAISS_INDEX}" \
    --faiss-id-mapping "${FAISS_ID_MAPPING}"

EXIT_CODE=$?

echo ""
echo "========================================="
echo "Validation completed with exit code: ${EXIT_CODE}"
echo "========================================="

exit ${EXIT_CODE}
