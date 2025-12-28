#!/bin/bash
#SBATCH --job-name=debug_bm25
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:30:00
#SBATCH --output=logs/debug_bm25_%j.out
#SBATCH --error=logs/debug_bm25_%j.err

module purge
module load 2023
module load Anaconda3/2023.07-2

eval "$(conda shell.bash hook)"
conda activate verlenv_retrieval

export WORK_DIR="/home/scur1900/darling_lukas/verl"
cd ${WORK_DIR}
export PYTHONPATH="${WORK_DIR}:${PYTHONPATH:-}"

python scripts/debug_corpus_loading.py
