#!/usr/bin/env python3
"""
Training entry point for Amazon SageMaker (Script Mode).

HOW THIS RUNS ON SAGEMAKER
--------------------------
1. You upload a dataset to S3 (e.g. s3://your-bucket/prefix/training/).
2. submit_training_job.py creates a *training job* and points SageMaker at this
   file as entry_point. SageMaker copies source_dir (this folder) into the
   container and runs something like:
     python train.py --epochs 3 --batch-size 32 ...
   Hyperparameters you define in the Estimator become CLI flags here.

3. SageMaker sets environment variables inside the container:
   - SM_CHANNEL_<NAME>  : path to input file channel (e.g. SM_CHANNEL_TRAINING)
   - SM_MODEL_DIR       : where you must write model artifacts (saved to S3)
   - SM_OUTPUT_DATA_DIR : optional auxiliary outputs
   - SM_NUM_GPUS        : number of GPUs on this instance

LOCAL SMOKE TEST (optional)
-------------------------
From this directory, with sample data under ./data/training:
  SM_CHANNEL_TRAINING=./data/training SM_MODEL_DIR=/tmp/model python train.py --epochs 1
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _env_channel(name: str, default: str) -> Path:
    """Resolve a SageMaker input channel path (or a local default)."""
    key = f"SM_CHANNEL_{name.upper()}"
    return Path(os.environ.get(key, default))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    # Example hyperparameters — add your own; mirror them in submit_training_job.py
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    # SageMaker may pass extra flags; ignore unknowns safely
    args, _unknown = parser.parse_known_args()
    return args


def main() -> None:
    args = parse_args()

    # Training data lives under the channel you named in submit_training_job.py (here: "training")
    training_dir = _env_channel("training", "./data/training")
    if not training_dir.is_dir():
        raise FileNotFoundError(
            f"Training channel not found: {training_dir}. "
            "On SageMaker, set inputs={'training': s3://...}; locally set SM_CHANNEL_TRAINING."
        )

    # You must write final artifacts under SM_MODEL_DIR (uploaded to S3 as model.tar.gz)
    model_dir = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    model_dir.mkdir(parents=True, exist_ok=True)

    # --- Replace this block with your real training (PyTorch, HF, etc.) ---
    print(f"Training dir: {training_dir.resolve()}")
    print(f"Hyperparameters: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.learning_rate}")

    # Minimal placeholder artifact so the job succeeds and produces a model archive
    manifest = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "note": "Replace train.py with your real training loop.",
    }
    (model_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # ----------------------------------------------------------------------


if __name__ == "__main__":
    main()
