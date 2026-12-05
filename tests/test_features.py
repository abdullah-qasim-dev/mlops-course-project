import pandas as pd

from src.data.validation import MODEL_FEATURE_COLUMNS, TARGET_COLUMN
from src.features.build_features import build_features


def test_build_features():
    data = pd.DataFrame({
        "Type": ["M", "L", "H"],
        "Air temperature": [298.1, 300.0, 299.5],
        "Process temperature": [308.6, 310.0, 309.5],
        "Rotational speed": [1551, 1400, 1600],
        "Torque": [42.8, 50.0, 35.0],
        "Tool wear": [0, 10, 20],
        "Machine failure": [0, 1, 0],
    })

    original_data = data.copy()

    X, y = build_features(data)

    assert list(X.columns) == MODEL_FEATURE_COLUMNS
    assert y.name == TARGET_COLUMN

    assert X.shape == (3, 6)
    assert len(y) == 3

    assert "Machine failure" not in X.columns

    pd.testing.assert_frame_equal(data, original_data)


def test_build_features_preserves_target_values():
    data = pd.DataFrame({
        "Type": ["M", "L"],
        "Air temperature": [298.1, 300.0],
        "Process temperature": [308.6, 310.0],
        "Rotational speed": [1551, 1400],
        "Torque": [42.8, 50.0],
        "Tool wear": [0, 10],
        "Machine failure": [0, 1],
    })

    _X, y = build_features(data)

    assert y.tolist() == [0, 1]