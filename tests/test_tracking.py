"""Tests for MLflow lineage helpers."""

import re

from src.models.tracking import dvc_md5, git_commit


def test_dvc_md5_reads_hash(tmp_path):
    """Test that the hash is read from a .dvc file."""

    dvc_file = tmp_path / "data.csv.dvc"
    dvc_file.write_text("outs:\n- md5: abc123\n  size: 10\n")

    assert dvc_md5(dvc_file) == "abc123"


def test_dvc_md5_missing_file(tmp_path):
    """Test that a missing .dvc file does not crash tracking."""

    assert dvc_md5(tmp_path / "missing.dvc") == "unknown"


def test_git_commit_format():
    """Test that the commit is a 40-character hash or 'unknown'."""

    assert re.fullmatch(r"[0-9a-f]{40}|unknown", git_commit())