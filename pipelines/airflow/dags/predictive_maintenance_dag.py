import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import pandas as pd
from airflow import DAG
from airflow.operators.python import PythonOperator
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", "/opt/project"))

if not PROJECT_ROOT.exists():
    PROJECT_ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(PROJECT_ROOT))

from src.data.validation import (
    MODEL_FEATURE_COLUMNS,
    TARGET_COLUMN,
    validate_data,
)
from src.data.preprocessing import create_preprocessor
from src.models.config import BEST_MODEL_PARAMETERS, RANDOM_STATE
from src.models.evaluate import evaluate_model

DATASET_PATH = PROJECT_ROOT / "data/raw/ai4i2020.csv"
ARTIFACT_DIR = PROJECT_ROOT / "pipelines/airflow/artifacts"

X_TRAIN_PATH = ARTIFACT_DIR / "X_train.csv"
X_TEST_PATH = ARTIFACT_DIR / "X_test.csv"
Y_TRAIN_PATH = ARTIFACT_DIR / "y_train.csv"
Y_TEST_PATH = ARTIFACT_DIR / "y_test.csv"

MODEL_PATH = ARTIFACT_DIR / "airflow_random_forest.joblib"
METRICS_PATH = ARTIFACT_DIR / "evaluation_metrics.json"


def prepare_data():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(DATASET_PATH)
    validate_data(data)

    X = data[MODEL_FEATURE_COLUMNS].copy()
    y = data[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_train.to_csv(X_TRAIN_PATH, index=False)
    X_test.to_csv(X_TEST_PATH, index=False)
    y_train.to_frame().to_csv(Y_TRAIN_PATH, index=False)
    y_test.to_frame().to_csv(Y_TEST_PATH, index=False)

    print("Data validation and preparation completed.")
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))


def train_model():
    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH)[TARGET_COLUMN]

    parameters = BEST_MODEL_PARAMETERS.copy()

    model = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", RandomForestClassifier(**parameters)),
    ])

    model.fit(X_train, y_train)

    joblib.dump(model, MODEL_PATH)

    print("Model training completed.")
    print("Model saved at:", MODEL_PATH)


def evaluate_trained_model():
    model = joblib.load(MODEL_PATH)

    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH)[TARGET_COLUMN]

    metrics, matrix = evaluate_model(model, X_test, y_test)

    results = {
        "metrics": metrics,
        "confusion_matrix": matrix,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("Evaluation results:")
    print(json.dumps(results, indent=4))

    if metrics["f1_score"] < 0.70:
        raise ValueError("F1 score is below minimum threshold 0.70.")

    if metrics["average_precision"] < 0.80:
        raise ValueError(
            "Average Precision is below minimum threshold 0.80."
        )

    print("Model passed performance requirements.")


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="predictive_maintenance_training",
    default_args=default_args,
    description="Predictive maintenance model training and evaluation",
    start_date=datetime(2026, 12, 7, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    tags=["mlops", "predictive-maintenance"],
) as dag:

    prepare_task = PythonOperator(
        task_id="prepare_data",
        python_callable=prepare_data,
    )

    train_task = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )

    evaluate_task = PythonOperator(
        task_id="evaluate_model",
        python_callable=evaluate_trained_model,
    )

    prepare_task >> train_task >> evaluate_task
