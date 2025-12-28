
# DARLING
This is the official implementation of the paper [Jointly Reinforcing Diversity and Quality of Language Model Generations](https://arxiv.org/abs/2509.02534).

## Getting Started for Training
Creating conda environment and install dependencies:

    conda create -n verlenv python=3.10
Installing PyTorch (here we only tested on cuda 12.8)

    pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
Install other dependencies:

    cd verl
    pip install -e ./
    # This code only uses FSDP. If you need to use megatron please remove USE_MEGATRON=0
    USE_MEGATRON=0  bash scripts/install_vllm_sglang_mcore.sh
    # vllm 0.8.3
    pip install vllm==0.8.3
    # flash-attn
    pip3 install flash-attn --no-build-isolation
To use Wandb, you would also need to set your api key:

    export WANDB_API_KEY=<your_api_key>


## Model Training Scripts

All model training scripts are located in [verl/scripts/model_training/](verl/scripts/model_training/).

### Available Training Scripts

1. **[darling_repro_run.sh](verl/scripts/model_training/darling_repro_run.sh)** - DARLING reproduction script for diversity-based RL training
   - Trains language models with diversity rewards using partition classifier
   - Supports wildchat dataset with configurable batch sizes and hyperparameters

2. **[train_retrieval_beir_reranker.sh](verl/scripts/model_training/train_retrieval_beir_reranker.sh)** - Retrieval quality training with reranker
   - Trains models for query rewriting to improve retrieval quality
   - Supports both FAISS and BM25 retrievers
   - Uses reranker + NDCG rewards

3. **[train_retrieval_beir_diversity_reranker.sh](verl/scripts/model_training/train_retrieval_beir_diversity_reranker.sh)** - Retrieval training with diversity + quality
   - Combines retrieval quality (NDCG/reranker) with diversity rewards (partition-based)
   - Supports multiplicative reward combination

4. **[serve_partition_classifier.sh](verl/scripts/model_training/serve_partition_classifier.sh)** - Serves the partition classifier for diversity rewards
   - Required when using partition-based diversity rewards

### Running DARLING Training

To run DARLING training with diversity rewards:

```bash
# 1. First, serve the partition classifier (required for diversity rewards)
cd darling_final/verl
sbatch scripts/model_training/serve_partition_classifier.sh

# 2. Run the training script
sbatch scripts/model_training/darling_repro_run.sh
```

The script automatically:
- Sets up the environment and conda activation
- Starts a local vLLM classifier server
- Configures GPU allocation
- Runs PPO training with diversity rewards

### Running Retrieval Training

For retrieval-based training:

```bash
# Quality-only training (with reranker)
sbatch verl/scripts/model_training/train_retrieval_beir_reranker.sh

# Quality + Diversity training
# First start the classifier server:
sbatch verl/scripts/model_training/serve_partition_classifier.sh
# Then run training:
sbatch verl/scripts/model_training/train_retrieval_beir_diversity_reranker.sh
```

### Configuration

All training scripts use SLURM job parameters and environment variables that you can modify:
- GPU allocation (`--gpus-per-node`)
- Time limits (`--time`)
- Batch sizes, learning rates, model paths (in the script configuration section)
- Dataset paths and retriever configuration

## Retrieval System Scripts

Retrieval system setup and training scripts are in [verl/scripts/retrieval/](verl/scripts/retrieval/).

### Data Preparation

- **[download_beir.sh](verl/scripts/retrieval/download_beir.sh)** - Download BEIR datasets
- **[build_fiqa_bm25.sh](verl/scripts/retrieval/build_fiqa_bm25.sh)** - Build BM25 index for FiQA
- **[build_fiqa_faiss.sh](verl/scripts/retrieval/build_fiqa_faiss.sh)** - Build FAISS index for FiQA

### Training Scripts

- **[train_retrieval_beir.sh](verl/scripts/train_retrieval_beir.sh)** - Basic BEIR retrieval training
- **[train_retrieval_beir_diversity.sh](verl/scripts/train_retrieval_beir_diversity.sh)** - BEIR training with diversity

### Testing & Validation

- **[test_query_retrieval.py](verl/scripts/retrieval/test_query_retrieval.py)** - Test query retrieval system
- **[test_retrieval_system.py](verl/scripts/retrieval/test_retrieval_system.py)** - Test end-to-end retrieval
- **[validate_training_setup.py](verl/scripts/retrieval/validate_training_setup.py)** - Validate training configuration

## Evaluation Scripts

All evaluation scripts are located in the [evals/](evals/) directory.

### Math Evaluation ([evals/math_evaluation/](evals/math_evaluation/))

Scripts for evaluating mathematical reasoning capabilities:

- **[eval.sh](evals/math_evaluation/sh/eval.sh)** - Basic math evaluation
- **[eval_baseline.sh](evals/math_evaluation/sh/eval_baseline.sh)** - Baseline model evaluation
- **[eval_pass_k_custom_model.sh](evals/math_evaluation/sh/eval_pass_k_custom_model.sh)** - Pass@k evaluation for custom models
- **[eval_pass_k_custom_model_parallel.sh](evals/math_evaluation/sh/eval_pass_k_custom_model_parallel.sh)** - Parallel Pass@k evaluation
- **[eval_seeds.sh](evals/math_evaluation/sh/eval_seeds.sh)** - Multi-seed evaluation
- **[eval_slurm.sh](evals/math_evaluation/sh/eval_slurm.sh)** - SLURM-based evaluation

Python evaluation scripts:
- **math_eval.py** - Main math evaluation script
- **math_eval_parallel.py** - Parallel evaluation
- **evaluate.py** - Evaluation utilities
- **rm_maj_eval.py** - Reward model majority voting evaluation

### Novelty Bench Evaluation ([evals/novelty-bench/](evals/novelty-bench/))

Scripts for evaluating model novelty and diversity:

- **[parallel_eval_7b.sh](evals/novelty-bench/parallel_eval_7b.sh)** - Parallel evaluation for 7B models
- **[parallel_eval_70b.sh](evals/novelty-bench/parallel_eval_70b.sh)** - Parallel evaluation for 70B models
- **[evaluate_classifier.py](evals/novelty-bench/src/classifier/evaluate_classifier.py)** - Classifier evaluation

### Creative Writing Bench ([evals/creative-writing-bench/](evals/creative-writing-bench/))

Scripts for evaluating creative writing capabilities (EQBench, etc.)

## Running Evaluations

```bash
# Math evaluation example
cd darling_final
bash evals/math_evaluation/sh/eval_pass_k_custom_model.sh

# Novelty bench evaluation
bash evals/novelty-bench/parallel_eval_7b.sh

# For SLURM-based evaluation
sbatch evals/math_evaluation/sh/eval_slurm.sh
```

## License
This project is licensed under the MIT License - see the `LICENSE` file for details.

## Citation
If you find DARLING useful, please consider citing:
```bibtex
@article{tianjian2025jointlyreinforcingdiversityquality,
	title        = {Jointly Reinforcing Diversity and Quality in Language Model Generations},
	author       = {Tianjian Li and Yiming Zhang and Ping Yu and Swarnadeep Saha and Daniel Khashabi and Jason Weston and Jack Lanchantin and Tianlu Wang},
	year         = 2025,
	journal      = {arXiv preprint arXiv:2509.02534},
	url          = {https://arxiv.org/abs/2509.02534},
	eprint       = {2509.02534},
	archiveprefix = {arXiv},
	primaryclass = {cs.CL},
}
```
