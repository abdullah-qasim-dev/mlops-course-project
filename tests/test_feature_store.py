from pathlib import Path

import pandas as pd
import pytest
from feast import FeatureStore


ROOT_DIR = Path(__file__).resolve().parents[1]

REPO_PATH = ROOT_DIR / "feature_store" / "feature_repo"

DATA_PATH = REPO_PATH / "data" / "machine_features.parquet"

REQUIRED_FEATURES = [
    "machine_features:Type",
    "machine_features:Air_temperature",
    "machine_features:Process_temperature",
    "machine_features:Rotational_speed",
    "machine_features:Torque",
    "machine_features:Tool_wear",
]


@pytest.fixture
def feature_store():
    if not DATA_PATH.is_file():
        pytest.skip("Feast feature data is not available.")

    if not (REPO_PATH / "data" / "online_store.db").is_file():
        pytest.skip("Feast online store has not been initialized.")

    return FeatureStore(repo_path=str(REPO_PATH))


def test_feature_data_exists():
    assert DATA_PATH.is_file()

    data = pd.read_parquet(DATA_PATH)

    assert len(data) == 10000
    assert "machine_record_id" in data.columns
    assert "event_timestamp" in data.columns


def test_online_feature_retrieval(feature_store):
    data = pd.read_parquet(DATA_PATH)

    record_id = data.iloc[0]["machine_record_id"]

    result = feature_store.get_online_features(
        features=REQUIRED_FEATURES,
        entity_rows=[
            {"machine_record_id": record_id}
        ],
    ).to_dict()

    assert result["machine_record_id"] == [record_id]

    for feature in [
        "Type",
        "Air_temperature",
        "Process_temperature",
        "Rotational_speed",
        "Torque",
        "Tool_wear",
    ]:
        assert feature in result
        assert result[feature][0] is not None