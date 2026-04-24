import os
import shutil
import subprocess
from pathlib import Path


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def main() -> None:
    """
    SageMaker entry point — runs the full DNABERT-2 GUE benchmark.

    Expects the 'train' channel to contain the GUE data directory tree:
        <channel>/GUE/EMP/H3/{train,dev,test}.csv
        <channel>/GUE/prom/...
        <channel>/GUE/splice/...
        <channel>/GUE/virus/...
        <channel>/GUE/mouse/...
        <channel>/GUE/tf/...
    """
    repo_root = Path(__file__).resolve().parents[1]

    # SageMaker mounts the 'train' channel at /opt/ml/input/data/train
    data_path = _env("SM_CHANNEL_TRAIN")
    if not data_path:
        raise RuntimeError("SM_CHANNEL_TRAIN is not set.")

    # SageMaker archives /opt/ml/model at the end of training and uploads to S3
    model_dir = Path(_env("SM_MODEL_DIR", "/opt/ml/model"))
    model_dir.mkdir(parents=True, exist_ok=True)

    finetune_dir = repo_root / "gh_DNABERT_2" / "finetune"
    if not finetune_dir.exists():
        raise FileNotFoundError(f"Missing finetune dir: {finetune_dir}")

    run_sh = finetune_dir / "scripts" / "run_dnabert2.sh"
    if not run_sh.exists():
        raise FileNotFoundError(f"Missing benchmark script: {run_sh}")

    # Run the full GUE benchmark; results land in finetune_dir/output/dnabert2/
    subprocess.check_call(
        ["bash", str(run_sh), data_path],
        cwd=str(finetune_dir),
    )

    # Copy all eval results into SM_MODEL_DIR so SageMaker saves them to S3
    results_src = finetune_dir / "output" / "dnabert2" / "results"
    if results_src.exists():
        results_dst = model_dir / "results"
        if results_dst.exists():
            shutil.rmtree(results_dst)
        shutil.copytree(results_src, results_dst)
        print(f"Results copied to {results_dst}")
    else:
        print("WARNING: no results directory found — eval_and_save_results may be False")


if __name__ == "__main__":
    main()

