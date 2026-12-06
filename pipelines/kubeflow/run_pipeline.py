
import os
import sys
from pathlib import Path

from kfp import local

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipelines.kubeflow.pipeline import predictive_maintenance_pipeline

DATASET_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"
CONFIG_PATH = ROOT_DIR / "configs" / "model_params.yaml"


def validate_runner_environment() -> None:
    if os.name == "nt":
        raise RuntimeError(
            "Run this DockerRunner pipeline from WSL, not native Windows. "
            "Enable Docker Desktop WSL Integration, then run "
            "`python3 -m pipelines.kubeflow.run_pipeline` from Ubuntu."
        )


if __name__ == "__main__":
    validate_runner_environment()

    local.init(
        runner=local.DockerRunner(),
        pipeline_root=str(ROOT_DIR),
    )

    pipeline_task = predictive_maintenance_pipeline(
        raw_dataset_uri=DATASET_PATH.as_uri(),
        model_config_uri=CONFIG_PATH.as_uri(),
    )

    print(f"Kubeflow pipeline execution completed: {ROOT_DIR}")
