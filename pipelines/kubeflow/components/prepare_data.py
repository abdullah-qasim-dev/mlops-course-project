
from kfp.dsl import Dataset, Input, Output, component


@component(
    base_image="python:3.11",
    packages_to_install=[
        "pandas",
        "numpy",
        "scikit-learn==1.5.2",
    ],
)
def prepare_data(
    raw_dataset: Input[Dataset],
    x_train: Output[Dataset],
    x_test: Output[Dataset],
    y_train: Output[Dataset],
    y_test: Output[Dataset],
):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    target_column = "Machine failure"

    categorical_features = ["Type"]

    numerical_features = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
    ]

    failure_mode_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

    required_columns = (
        categorical_features
        + numerical_features
        + [target_column]
        + failure_mode_columns
    )

    data = pd.read_csv(raw_dataset.path)

    missing_columns = sorted(
        set(required_columns) - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if data.empty:
        raise ValueError("Dataset is empty.")

    if data.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    if data.duplicated().any():
        raise ValueError("Dataset contains duplicate rows.")

    if not data["Type"].isin(["L", "M", "H"]).all():
        raise ValueError("Invalid machine Type.")

    numeric_columns = numerical_features + [
        target_column
    ] + failure_mode_columns

    if not all(
        pd.api.types.is_numeric_dtype(data[column])
        for column in numeric_columns
    ):
        raise TypeError("Some numeric columns have invalid types.")

    if not np.isfinite(
        data[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError("Dataset contains infinite values.")

    if not data[[target_column] + failure_mode_columns].isin([0, 1]).all().all():
        raise ValueError("Target or failure mode columns are invalid.")

    if (data[numerical_features] < 0).any().any():
        raise ValueError("Negative sensor values found.")

    X = data[categorical_features + numerical_features].copy()
    y = data[target_column].copy()

    X_train_data, X_test_data, y_train_data, y_test_data = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
    )

    X_train_data.to_csv(x_train.path, index=False)
    X_test_data.to_csv(x_test.path, index=False)
    y_train_data.to_frame().to_csv(y_train.path, index=False)
    y_test_data.to_frame().to_csv(y_test.path, index=False)

    print("Data preparation completed.")
    print("Training features:", X_train_data.shape)
    print("Testing features:", X_test_data.shape)
    print("Training targets:", y_train_data.shape)
    print("Testing targets:", y_test_data.shape)
