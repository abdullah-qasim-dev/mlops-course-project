
from kfp.dsl import component, Dataset, Input, Metrics, Model, Output


@component(
    base_image="python:3.11",
    packages_to_install=[
        "pandas",
        "numpy",
        "scikit-learn==1.5.2",
        "joblib",
    ],
)
def evaluate_model(
    trained_model: Input[Model],
    x_test: Input[Dataset],
    y_test: Input[Dataset],
    evaluation_metrics: Output[Metrics],
):
    import joblib
    import pandas as pd

    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    model = joblib.load(trained_model.path)

    X = pd.read_csv(x_test.path)
    y = pd.read_csv(y_test.path)["Machine failure"]

    predictions = model.predict(X)
    failure_scores = model.predict_proba(X)[:, 1]

    precision = precision_score(
        y, predictions, zero_division=0
    )

    recall = recall_score(
        y, predictions, zero_division=0
    )

    f1 = f1_score(
        y, predictions, zero_division=0
    )

    average_precision = average_precision_score(
        y, failure_scores
    )

    matrix = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).tolist()

    evaluation_metrics.log_metric("precision", float(precision))
    evaluation_metrics.log_metric("recall", float(recall))
    evaluation_metrics.log_metric("f1_score", float(f1))
    evaluation_metrics.log_metric(
        "average_precision", float(average_precision)
    )

    print("Evaluation results:")
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Average Precision:", average_precision)
    print("Confusion Matrix:", matrix)

    if f1 < 0.70:
        raise ValueError(
            f"F1 score {f1:.4f} is below minimum 0.70."
        )

    if average_precision < 0.80:
        raise ValueError(
            f"Average Precision {average_precision:.4f} "
            "is below minimum 0.80."
        )

    print("Model passed performance requirements.")
