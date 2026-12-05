"""Load model configuration from YAML."""

from pathlib import Path

import yaml

CONFIG_PATH = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "model_params.yaml"
)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

RANDOM_STATE = CONFIG["random_state"]

BEST_MODEL_PARAMETERS = CONFIG["best_model_parameters"]
BEST_MODEL_PARAMETERS["random_state"] = RANDOM_STATE
BEST_MODEL_PARAMETERS["n_jobs"] = 2