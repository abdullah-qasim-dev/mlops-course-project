"""Materialize machine sensor features into the Feast online store."""

import sys
from pathlib import Path

import pandas as pd
from feast import FeatureStore


REPO_PATH = Path(__file__).resolve().parent
DATA_PATH = REPO_PATH / "data" / "machine_features.parquet"

# Make Feast entity and feature definitions importable.
sys.path.insert(0, str(REPO_PATH))

from entities import machine_record
from feature_views import machine_features


def materialize_features() -> None:
    """Register and materialize machine sensor features."""

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Feature data not found: {DATA_PATH}. "
            "Run prepare_data.py first."
        )

    # Load prepared feature data.
    data = pd.read_parquet(DATA_PATH)

    # Initialize Feast.
    store = FeatureStore(repo_path=str(REPO_PATH))

    # Register entity and feature view.
    store.apply([machine_record, machine_features])

    # Determine the materialization time range.
    start_date = data["event_timestamp"].min().to_pydatetime()
    end_date = data["event_timestamp"].max().to_pydatetime()

    # Load features into the online store.
    store.materialize(
        start_date=start_date,
        end_date=end_date,
    )

    print("Feast materialization completed successfully!")
    print(f"Records processed: {len(data)}")
    print(f"Materialized from: {start_date}")
    print(f"Materialized until: {end_date}")


if __name__ == "__main__":
    materialize_features()