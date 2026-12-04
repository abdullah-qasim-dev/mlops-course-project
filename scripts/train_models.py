
"""Train, compare, and evaluate baseline models with MLflow tracking."""

from pathlib import Path
from tempfile import TemporaryDirectory
import time

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split

from src.models.tracking import log_lineage, configure_tracking
from src.data.preprocessing import preprocess_data
from src.data.validation import validate_data
from src.features.build_features import build_features
from src.models.evaluate import evaluate_model
from src.models.train import create_models, train_model


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"
TRACKING_DIR = ROOT_DIR / "mlruns"

EXPERIMENT_NAME = "AI4I Predictive Maintenance"
REGISTERED_MODEL_NAME = "PredictiveMaintenanceModel"

RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2


def main() -> None:
    """Compare baseline models and register the selected final model."""

    # Load and validate dataset
    data = pd.read_csv(RAW_DATA_PATH)
    validate_data(data)

    X, y = build_features(data)

    # Split training and testing data
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Split training data into fitting and validation sets
    X_fit_raw, X_validation_raw, y_fit, y_validation = train_test_split(
        X_train_raw,
        y_train,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    X_fit, X_validation, _ = preprocess_data(
        X_fit_raw,
        X_validation_raw,
    )

    # Configure DagsHub or local MLflow tracking
    configure_tracking(TRACKING_DIR)

    # Create or select MLflow experiment
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(name=EXPERIMENT_NAME)

    mlflow.set_experiment(EXPERIMENT_NAME)

    # Train and evaluate baseline models
    validation_metrics = {}
    models = create_models()

    for model_name, model in models.items():

        with mlflow.start_run(run_name=f"validation_{model_name}"):

            parameters = {"model_name": model_name}
            parameters.update(
                {
                    name: str(value)
                    for name, value in model.get_params().items()
                }
            )

            log_lineage()
            mlflow.log_params(parameters)

            training_start = time.perf_counter()

            train_model(model, X_fit, y_fit)

            training_seconds = time.perf_counter() - training_start

            mlflow.log_metric(
                "training_seconds",
                training_seconds,
            )

            metrics, matrix = evaluate_model(
                model,
                X_validation,
                y_validation,
            )

            validation_metrics[model_name] = metrics

            mlflow.log_metrics(
                {
                    f"validation_{name}": value
                    for name, value in metrics.items()
                }
            )

            mlflow.log_dict(
                {
                    "labels": [0, 1],
                    "matrix": matrix,
                },
                "validation_confusion_matrix.json",
            )

            trusted_types = (
                ["sklearn.tree._tree.Tree"]
                if model_name in {"decision_tree", "random_forest"}
                else None
            )

            # Log validation model (not registered)
            mlflow.sklearn.log_model(
                model,
                name="model",
                skops_trusted_types=trusted_types,
            )

        print(f"{model_name} validation metrics: {metrics}")

    # Select best model using validation Average Precision
    best_model_name = max(
        validation_metrics,
        key=lambda name: validation_metrics[name]["average_precision"],
    )

    # Prepare final training and testing data
    X_train, X_test, final_preprocessor = preprocess_data(
        X_train_raw,
        X_test_raw,
    )

    if not X_train.columns.equals(X_test.columns):
        raise ValueError(
            "Final training and test feature columns do not match."
        )

    # Train selected model on complete training data
    final_model = clone(models[best_model_name])

    final_training_start = time.perf_counter()

    train_model(final_model, X_train, y_train)

    final_training_seconds = (
        time.perf_counter() - final_training_start
    )

    # Evaluate final model on test data
    test_metrics, test_matrix = evaluate_model(
        final_model,
        X_test,
        y_test,
    )

    # Log and register final model
    with mlflow.start_run(run_name=f"final_{best_model_name}"):

        log_lineage()

        mlflow.log_metric(
            "training_seconds",
            final_training_seconds,
        )

        parameters = {
            "model_name": best_model_name,
            "selected_by": "validation_average_precision",
        }

        parameters.update(
            {
                name: str(value)
                for name, value in final_model.get_params().items()
            }
        )

        mlflow.log_params(parameters)

        mlflow.log_metric(
            "selected_validation_average_precision",
            validation_metrics[best_model_name]["average_precision"],
        )
        # Document why this model was selected
        selection_reason = (
            f"{best_model_name} was selected because it achieved "
            f"the highest validation Average Precision of "
            f"{validation_metrics[best_model_name]['average_precision']:.4f}."
        )

        mlflow.set_tag("model_selection_metric", "average_precision")
        mlflow.set_tag("model_selection_reason", selection_reason)

        # Log validation scores of all candidate models
        mlflow.log_metrics({
            f"candidate_{name}_validation_average_precision": metrics["average_precision"]
            for name, metrics in validation_metrics.items()
        })

        mlflow.log_metrics(
            {
                f"test_{name}": value
                for name, value in test_metrics.items()
            }
        )

        mlflow.log_dict(
            {
                "labels": [0, 1],
                "matrix": test_matrix,
            },
            "test_confusion_matrix.json",
        )

        trusted_types = (
            ["sklearn.tree._tree.Tree"]
            if best_model_name in {"decision_tree", "random_forest"}
            else None
        )

        # Log and register only the final selected model
        model_info = mlflow.sklearn.log_model(
            final_model,
            name="model",
            skops_trusted_types=trusted_types,
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        print("Final model logged successfully.")
        print("Model URI:", model_info.model_uri)

        # Save preprocessor as an MLflow artifact
        with TemporaryDirectory() as temporary_directory:

            preprocessor_path = (
                Path(temporary_directory) / "preprocessor.joblib"
            )

            joblib.dump(
                final_preprocessor,
                preprocessor_path,
            )

            mlflow.log_artifact(
                str(preprocessor_path),
                artifact_path="preprocessor",
            )

    # Display final results
    print(
        f"Selected model by validation Average Precision: "
        f"{best_model_name}"
    )

    print(f"Final test metrics: {test_metrics}")

    print(
        f"Final test confusion matrix (labels 0, 1): "
        f"{test_matrix}"
    )

    print("MLflow tracking URI:", mlflow.get_tracking_uri())


if __name__ == "__main__":
    main()
