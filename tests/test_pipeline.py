import joblib
import pandas as pd

from scripts import prepare_data


def create_test_dataset():
    rows = 100

    data = pd.DataFrame({
        "Type": ["LMH"[i % 3] for i in range(rows)],
        "Air temperature": [298.0 + i * 0.01 for i in range(rows)],
        "Process temperature": [308.0 + i * 0.01 for i in range(rows)],
        "Rotational speed": [1400 + i for i in range(rows)],
        "Torque": [30.0 + i * 0.1 for i in range(rows)],
        "Tool wear": [i for i in range(rows)],
        "Machine failure": [1 if i % 5 == 0 else 0 for i in range(rows)],
        "TWF": [0] * rows,
        "HDF": [0] * rows,
        "PWF": [0] * rows,
        "OSF": [0] * rows,
        "RNF": [0] * rows,
    })

    return data


def test_data_preparation_pipeline(tmp_path, monkeypatch):
    raw_data_path = tmp_path / "ai4i2020.csv"
    output_dir = tmp_path / "processed"

    data = create_test_dataset()
    data.to_csv(raw_data_path, index=False)

    monkeypatch.setattr(
        prepare_data,
        "RAW_DATA_PATH",
        raw_data_path
    )

    monkeypatch.setattr(
        prepare_data,
        "OUTPUT_DIR",
        output_dir
    )

    prepare_data.main()

    assert (output_dir / "X_train.csv").is_file()
    assert (output_dir / "X_test.csv").is_file()
    assert (output_dir / "y_train.csv").is_file()
    assert (output_dir / "y_test.csv").is_file()
    assert (output_dir / "preprocessor.joblib").is_file()

    X_train = pd.read_csv(output_dir / "X_train.csv")
    X_test = pd.read_csv(output_dir / "X_test.csv")

    y_train = pd.read_csv(output_dir / "y_train.csv")
    y_test = pd.read_csv(output_dir / "y_test.csv")

    assert len(X_train) == 80
    assert len(X_test) == 20

    assert len(y_train) == 80
    assert len(y_test) == 20

    assert not X_train.isna().any().any()
    assert not X_test.isna().any().any()

    assert list(X_train.columns) == list(X_test.columns)

    preprocessor = joblib.load(
        output_dir / "preprocessor.joblib"
    )

    assert preprocessor is not None