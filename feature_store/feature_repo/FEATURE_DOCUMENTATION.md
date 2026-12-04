# Feast Feature Store Documentation

## Project
Predictive Maintenance

## Entity
- Name: machine_record_id
- Type: String
- Description: Unique identifier for each machine sensor record.

## Feature View
- Name: machine_features
- Source: data/machine_features.parquet
- Online Store: SQLite
- Provider: Local
- TTL: 365 days

## Features

| Feature Name | Data Type | Description |
|---|---|---|
| Type | String | Machine quality type (L, M, or H). |
| Air_temperature | Float32 | Air temperature in Kelvin. |
| Process_temperature | Float32 | Process temperature in Kelvin. |
| Rotational_speed | Int64 | Machine rotational speed in RPM. |
| Torque | Float32 | Machine torque in Nm. |
| Tool_wear | Int64 | Tool wear measured in minutes. |

## Data Statistics
- Total Records: 10,000
- Historical Data Format: Parquet
- Online Store Format: SQLite

## Operations
1. prepare_data.py: Prepares sensor features.
2. materialize.py: Loads features into the online store.
3. get_features.py: Retrieves historical features.
4. Online retrieval: Retrieves features for individual machine records.