
from kfp.dsl import component, Dataset, Input, Model, Output


@component(
    base_image="python:3.11",
    packages_to_install=[
        "pandas",
        "numpy",
        "scikit-learn==1.5.2",
        "joblib",
        "pyyaml",
    ],
)
def train_model(
    x_train: Input[Dataset],
    y_train: Input[Dataset],
    model_config: Input[Dataset],
    trained_model: Output[Model],
):
    import joblib
    import pandas as pd
    import yaml
    from pathlib import Path
    from urllib.parse import unquote, urlparse

    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    config_path = model_config.path
    parsed_uri = urlparse(config_path)

    if parsed_uri.scheme == "file":
        config_path = unquote(parsed_uri.path)

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    random_state = config["random_state"]
    model_parameters = config["best_model_parameters"].copy()

    model_parameters["random_state"] = random_state
    model_parameters["n_jobs"] = 2

    categorical_features = ["Type"]

    numerical_features = [
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
    ]

    X = pd.read_csv(x_train.path)
    y = pd.read_csv(y_train.path)["Machine failure"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", StandardScaler(), numerical_features),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical_features,
            ),
        ],
        verbose_feature_names_out=False,
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(**model_parameters)),
    ])

    model.fit(X, y)

    joblib.dump(model, trained_model.path)

    trained_model.metadata["framework"] = "scikit-learn"
    trained_model.metadata["model_type"] = "RandomForestClassifier"

    print("Model training completed.")
    print("Training rows:", len(X))
    print("Model parameters:", model_parameters)
    print("Model saved at:", trained_model.path)
