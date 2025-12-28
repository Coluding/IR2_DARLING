#!/bin/bash
#SBATCH --job-name=check_qrels
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/check_qrels_coverage_%j.out
#SBATCH --error=logs/check_qrels_coverage_%j.err

##############################
# CONFIGURATION
##############################
BEIR_DATASET=${1:-msmarco}
SPLIT=${2:-train}

BEIR_DIR="/home/scur1900/scratch_shared/${BEIR_DATASET}"
ID_MAPPING="${BEIR_DIR}/faiss/id_mapping.pkl"

##############################
# ENVIRONMENT SETUP
##############################
module purge
module load 2023
module load Anaconda3/2023.07-2

eval "$(conda shell.bash hook)"
conda activate verlenv

set -euo pipefail

WORK_DIR="/gpfs/home4/scur1900/darling_lukas"
cd ${WORK_DIR}
export PYTHONPATH="${WORK_DIR}/verl:${PYTHONPATH:-}"

echo "========== ENV INFO =========="
echo "Node: $(hostname)"
echo "Working Directory: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"
echo "BEIR Dataset: ${BEIR_DATASET}"
echo "Split: ${SPLIT}"
echo "=============================="

##############################
# RUN COVERAGE CHECK
##############################
echo ""
echo "========================================="
echo "Running Qrels Coverage Check"
echo "========================================="
echo "Dataset: ${BEIR_DIR}"
echo "ID Mapping: ${ID_MAPPING}"
echo "Split: ${SPLIT}"
echo ""

python3 verl/scripts/retrieval/check_qrels_coverage.py \
    --beir-dataset "${BEIR_DIR}" \
    --id-mapping "${ID_MAPPING}" \
    --split "${SPLIT}"

EXIT_CODE=$?

echo ""
echo "========================================="
echo "Check completed with exit code: ${EXIT_CODE}"
echo "========================================="

exit ${EXIT_CODE}
