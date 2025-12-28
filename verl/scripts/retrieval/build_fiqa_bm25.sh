#!/bin/bash
#SBATCH --job-name=build_fiqa_bm25
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=01:00:00
#SBATCH --output=logs/build_fiqa_bm25_%j.out
#SBATCH --error=logs/build_fiqa_bm25_%j.err

module purge
module load 2023
module load Anaconda3/2023.07-2

eval "$(conda shell.bash hook)"
conda activate verlenv
#conda install -y -c conda-forge openjdk=21
export JAVA_HOME=$CONDA_PREFIX
export PYTHONPATH=$PYTHONPATH:/home/scur1900/darling_lukas/verl
#pip install pyserini==0.21.0


cd /gpfs/home4/scur1900/darling_lukas

python3 /gpfs/home4/scur1900/darling_lukas/verl/scripts/retrieval/build_beir_bm25_index.py \
  --beir-dataset /home/scur1900/darling_lukas/verl/scripts/datasets/fiqa \
  --output-dir /home/scur1900/darling_lukas/verl/scripts/datasets/fiqa/bm25_index \
  --threads 64 \
  --split test \

echo "fiqa bm25 index build complete!"
