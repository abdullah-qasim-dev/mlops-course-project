from pathlib import Path

import joblib
import pandas as pd
import pytest

from sklearn.model_selection import train_test_split

from src.data.validation import validate_data
from src.features.build_features import build_features
from src.models.evaluate import evaluate_model


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"

MODEL_PATH = ROOT_DIR / "models" / "final_random_forest.joblib"

MINIMUM_F1_SCORE = 0.70
MINIMUM_AVERAGE_PRECISION = 0.80


@pytest.fixture
def model_results():
    if not DATA_PATH.is_file():
        pytest.skip("Raw dataset is not available.")

    if not MODEL_PATH.is_file():
        pytest.skip("Final trained model is not available.")

    data = pd.read_csv(DATA_PATH)

    validate_data(data)

    X, y = build_features(data)

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = joblib.load(MODEL_PATH)

    metrics, confusion_matrix = evaluate_model(
        model,
        X_test,
        y_test,
    )

    return metrics, confusion_matrix


def test_minimum_f1_score(model_results):
    metrics, _ = model_results

    assert metrics["f1_score"] >= MINIMUM_F1_SCORE


def test_minimum_average_precision(model_results):
    metrics, _ = model_results

    assert (
        metrics["average_precision"]
        >= MINIMUM_AVERAGE_PRECISION
    )


def test_confusion_matrix_shape(model_results):
    _, matrix = model_results

    assert len(matrix) == 2
    assert len(matrix[0]) == 2
    assert len(matrix[1]) == 2