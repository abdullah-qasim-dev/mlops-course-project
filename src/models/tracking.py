
"""Helpers that record code and data lineage on MLflow runs."""

import os
import re
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import mlflow


ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DATA_DVC_FILE = "data/raw/ai4i2020.csv.dvc"
PROCESSED_DATA_DVC_FILE = "data/processed.dvc"


def configure_tracking(local_tracking_dir: Path) -> None:
    """Configure DagsHub tracking or fall back to local SQLite."""

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        print("Using remote MLflow tracking:", tracking_uri)

    else:
        local_tracking_dir.mkdir(parents=True, exist_ok=True)

        tracking_database = local_tracking_dir / "mlflow.db"

        mlflow.set_tracking_uri(
            f"sqlite:///{tracking_database.as_posix()}"
        )

        print("Using local MLflow tracking.")


def _run_git(*args: str) -> str:
    """Run a git command in the project root and return its output."""

    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT_DIR,
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def git_commit() -> str:
    """Return the current Git commit hash, or 'unknown'."""

    try:
        return _run_git("rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_is_dirty() -> str:
    """Return 'true' if tracked files have uncommitted changes."""

    try:
        changes = _run_git(
            "status",
            "--porcelain",
            "--untracked-files=no",
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"

    return "true" if changes else "false"


def dvc_md5(dvc_file: str | Path) -> str:
    """Read the data hash stored in a .dvc pointer file."""

    try:
        file_path = ROOT_DIR / dvc_file
        file_text = file_path.read_text(encoding="utf-8")
    except OSError:
        return "unknown"

    match = re.search(r"md5:\s*(\S+)", file_text)

    return match.group(1) if match else "unknown"


def package_version(name: str) -> str:
    """Return an installed package version, or 'unknown'."""

    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def log_lineage() -> None:
    """Tag the active MLflow run with code and data versions."""

    mlflow.set_tags({
        "git_commit": git_commit(),
        "git_dirty": git_is_dirty(),
        "dvc_raw_data_md5": dvc_md5(RAW_DATA_DVC_FILE),
        "dvc_processed_data_md5": dvc_md5(PROCESSED_DATA_DVC_FILE),
        "feast_version": package_version("feast"),
    })
