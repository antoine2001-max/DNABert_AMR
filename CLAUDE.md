# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Fine-tuning DNABERT-2 (a genomic foundation model) on AMR (Antimicrobial Resistance) classification tasks, deployed via Amazon SageMaker. The workflow originates in `Notebooks/Part1-Benchmark.ipynb` and runs training on AWS.

## Environment

The conda environment for this project is `pytorch_p310` (Python 3.10, PyTorch 2.2.2, CUDA 12.1).

```bash
conda activate pytorch_p310
```

For local dependency installation (lighter set):
```bash
pip install -r requirements.txt
```

## Running Training

**Local smoke test** (from repo root):
```bash
SM_CHANNEL_TRAINING=./data/training SM_MODEL_DIR=/tmp/model python train.py --epochs 1
```

**Run a single benchmark task** (from `gh_DNABERT_2/finetune/`):
```bash
python train.py \
  --model_name_or_path zhihan1996/DNABERT-2-117M \
  --data_path <data_path>/GUE/EMP/H3 \
  --kmer -1 \
  --model_max_length 128 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 16 \
  --learning_rate 3e-5 \
  --num_train_epochs 3 \
  --fp16 \
  --output_dir output/dnabert2
```

**Submit to SageMaker** (from repo root):
```bash
export SAGEMAKER_ROLE_ARN="arn:aws:iam::820955066009:role/service-role/AmazonSageMaker-ExecutionRole-20250719T153234"
export SAGEMAKER_BUCKET="sagemakergue"
export AWS_DEFAULT_REGION="us-east-2"
python submit_training_job.py
```

## Architecture

### Two `train.py` files — different purposes

| File | Purpose |
|------|---------|
| `train.py` (root) | SageMaker Script Mode skeleton — reads `SM_CHANNEL_*` env vars, writes to `SM_MODEL_DIR`. Replace its training loop with real logic. |
| `gh_DNABERT_2/finetune/train.py` | Actual DNABERT-2 fine-tuning logic — HuggingFace Trainer, LoRA support, classification metrics (accuracy, F1, MCC). |

### SageMaker job flow

`Notebooks/Part1-Benchmark.ipynb` → `HuggingFace` estimator with `entry_point="scripts/run_benchmark.py"`, `source_dir="."` →  
`scripts/run_benchmark.py` (Python entry point on the container) → reads `SM_CHANNEL_TRAIN`, calls `scripts/benchmark.py` (bash) with `data_path` →  
`benchmark.py` calls `python train.py` (i.e., `gh_DNABERT_2/finetune/train.py`) for each GUE benchmark task.

The `source_dir="."` means the full repo root is uploaded to SageMaker, so `gh_DNABERT_2/finetune/` must be present.

### Data format

`gh_DNABERT_2/finetune/train.py` expects CSV files with a header, then either:
- Two columns: `[sequence, label]` — single-sequence classification
- Three columns: `[seq1, seq2, label]` — sequence-pair classification

GUE benchmark data lives at `<data_path>/GUE/{EMP,prom,splice,virus,mouse,tf}/<task>/` with `train.csv`, `dev.csv`, `test.csv`.

Training data for AMR is sourced from NCBI (`data_AMR/ncbi_dataset/`).

### LoRA support

`gh_DNABERT_2/finetune/train.py` supports LoRA via `--use_lora`, `--lora_r`, `--lora_alpha`, `--lora_target_modules` (comma-separated, default `query,value`).

## Key AWS Config

- **Region**: `us-east-2`
- **Bucket**: `sagemakergue`
- **SageMaker role**: `arn:aws:iam::820955066009:role/service-role/AmazonSageMaker-ExecutionRole-20250719T153234`
- **Instance type**: `ml.g4dn.xlarge` (GPU)
- **HuggingFace container**: `transformers==4.56.2`, `pytorch==2.8.0`, `py312`
