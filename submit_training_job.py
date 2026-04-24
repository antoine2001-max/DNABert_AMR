#!/usr/bin/env python3
"""
Submit a SageMaker *training job* from your laptop (or any machine with AWS creds).

PREREQUISITES
-------------
1. AWS CLI or environment configured (e.g. aws configure, or SSO, or env vars).
2. An IAM role ARN that SageMaker can assume to run training and access S3.
   Example: arn:aws:iam::123456789012:role/SageMakerExecutionRole
   That role needs trust for sagemaker.amazonaws.com and policies for S3 (your
   bucket) and ECR (to pull the framework image).

3. An S3 bucket in the same region you pass below for:
   - training data (input)
   - model output (SageMaker writes here automatically when you set output_path)

USAGE
-----
  cd /path/to/J_project/Sagemaker
  pip install -r requirements.txt

  export SAGEMAKER_ROLE_ARN="arn:aws:iam::ACCOUNT:role/YourSageMakerRole"
  export SAGEMAKER_BUCKET="your-bucket-name"
  export AWS_DEFAULT_REGION="us-east-1"   # or your region

  # Put training files under s3://$SAGEMAKER_BUCKET/prefix/training/ ...
  python submit_training_job.py

After the job starts, follow it in the AWS Console: SageMaker → Training → Training jobs,
or use: aws sagemaker describe-training-job --training-job-name <name>

CUSTOMIZATION
-------------
- Change instance_type / instance_count for cost vs speed (use GPU types for deep learning).
- Match hyperparameters here with argparse in train.py.
- Bump framework_version / py_version to a combo supported by your SageMaker region
  (see AWS docs: "SageMaker PyTorch supported versions").
"""

from __future__ import annotations

import os
from pathlib import Path

import boto3
from sagemaker.pytorch import PyTorch
from sagemaker.session import Session


def main() -> None:
    # Role SageMaker assumes inside AWS to access S3, CloudWatch Logs, etc.
    role = os.environ.get("SAGEMAKER_ROLE_ARN")
    if not role:
        raise SystemExit(
            "Set SAGEMAKER_ROLE_ARN to the execution role ARN (see docstring at top of this file)."
        )

    bucket = os.environ.get("SAGEMAKER_BUCKET")
    if not bucket:
        raise SystemExit("Set SAGEMAKER_BUCKET to your S3 bucket name (no s3:// prefix).")

    region = os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION")
    if region:
        boto_sess = boto3.Session(region_name=region)
        sagemaker_session = Session(boto_session=boto_sess, default_bucket=bucket)
    else:
        sagemaker_session = Session(default_bucket=bucket)

    base = Path(__file__).resolve().parent
    job_name = os.environ.get("SAGEMAKER_JOB_NAME") or None  # optional; None lets SageMaker pick a unique name

    # S3 URI where training data was uploaded (must exist before running)
    train_prefix = os.environ.get("SAGEMAKER_TRAINING_PREFIX", "sagemaker/demo/training")
    training_s3 = f"s3://{bucket}/{train_prefix}"

    # S3 prefix for model.tar.gz and checkpoints written by SageMaker
    output_prefix = os.environ.get("SAGEMAKER_OUTPUT_PREFIX", "sagemaker/demo/output")

    estimator = PyTorch(
        entry_point="train.py",
        source_dir=str(base),
        role=role,
        sagemaker_session=sagemaker_session,
        framework_version="2.1.0",
        py_version="py310",
        instance_type=os.environ.get("SAGEMAKER_INSTANCE_TYPE", "ml.m5.large"),
        instance_count=int(os.environ.get("SAGEMAKER_INSTANCE_COUNT", "1")),
        hyperparameters={
            "epochs": int(os.environ.get("SM_HP_EPOCHS", "2")),
            "batch-size": int(os.environ.get("SM_HP_BATCH_SIZE", "16")),
            "learning-rate": float(os.environ.get("SM_HP_LR", "0.001")),
        },
        output_path=f"s3://{bucket}/{output_prefix}",
        code_location=f"s3://{bucket}/{output_prefix}/source",
        # Set to True while iterating so the same job name can be reused after failure
        disable_profiler=True,
    )

    # Channel name "training" -> SM_CHANNEL_TRAINING inside train.py
    estimator.fit(
        inputs={"training": training_s3},
        job_name=job_name,
        wait=os.environ.get("SAGEMAKER_WAIT", "true").lower() in ("1", "true", "yes"),
    )

    print("Training job finished. Model artifacts:", estimator.model_data)


if __name__ == "__main__":
    main()
