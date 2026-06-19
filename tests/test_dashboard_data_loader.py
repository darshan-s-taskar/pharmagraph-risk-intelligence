"""Tests for dashboard artifact loading."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from dashboard.data_loader import (
    EXPECTED_ARTIFACTS,
    artifact_exists,
    get_artifact_status,
    load_csv_artifact,
    load_executive_overview_data,
    load_json_artifact,
    resolve_project_path,
)


FORBIDDEN_FILES = {
    "attack_manifest.csv",
    "labels_batches.csv",
    "labels_nodes.csv",
    "labels_edges.csv",
}


def test_project_root_path_resolution(tmp_path: Path) -> None:
    resolved = resolve_project_path("results/example.json", tmp_path)
    assert resolved == tmp_path / "results" / "example.json"


def test_json_loading(tmp_path: Path) -> None:
    path = tmp_path / "results" / "sample.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"value": 7}), encoding="utf-8")

    result = load_json_artifact("results/sample.json", tmp_path)

    assert result["exists"] is True
    assert result["data"] == {"value": 7}
    assert result["error_message"] is None


def test_csv_loading(tmp_path: Path) -> None:
    path = tmp_path / "results" / "sample.csv"
    path.parent.mkdir(parents=True)
    path.write_text("batch_id,score\nB001,0.7\n", encoding="utf-8")

    result = load_csv_artifact("results/sample.csv", tmp_path)

    assert result["exists"] is True
    assert list(result["data"].columns) == ["batch_id", "score"]
    assert result["data"].iloc[0]["batch_id"] == "B001"


def test_missing_artifact_handling(tmp_path: Path) -> None:
    json_result = load_json_artifact("results/missing.json", tmp_path)
    csv_result = load_csv_artifact("results/missing.csv", tmp_path)

    assert json_result["exists"] is False
    assert json_result["data"] == {}
    assert csv_result["exists"] is False
    assert isinstance(csv_result["data"], pd.DataFrame)
    assert csv_result["data"].empty


def test_malformed_json_handling(tmp_path: Path) -> None:
    path = tmp_path / "results" / "bad.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not valid json", encoding="utf-8")

    result = load_json_artifact("results/bad.json", tmp_path)

    assert result["exists"] is True
    assert result["data"] == {}
    assert "Malformed JSON" in result["error_message"]


def test_malformed_csv_handling(tmp_path: Path) -> None:
    path = tmp_path / "results" / "bad.csv"
    path.parent.mkdir(parents=True)
    path.write_text('batch_id,score\n"B001,0.5\nB002,0.6\n', encoding="utf-8")

    result = load_csv_artifact("results/bad.csv", tmp_path)

    assert result["exists"] is True
    assert result["data"].empty
    assert "Malformed CSV" in result["error_message"]


def test_artifact_exists(tmp_path: Path) -> None:
    path = tmp_path / "results" / "gnn_sage.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    assert artifact_exists("results/gnn_sage.json", tmp_path) is True
    assert artifact_exists("results/missing.json", tmp_path) is False


def test_artifact_status_schema(tmp_path: Path) -> None:
    records = get_artifact_status(tmp_path)

    assert len(records) == len(EXPECTED_ARTIFACTS)
    for record in records:
        assert set(record) == {
            "key",
            "display_name",
            "relative_path",
            "exists",
            "category",
            "required_for_dashboard",
            "error_message",
        }


def test_forbidden_files_are_not_in_expected_artifact_registry() -> None:
    paths = [artifact["relative_path"] for artifact in EXPECTED_ARTIFACTS]
    assert not any(forbidden in path for forbidden in FORBIDDEN_FILES for path in paths)


def test_forbidden_artifact_paths_raise() -> None:
    with pytest.raises(ValueError, match="Forbidden dashboard artifact path"):
        load_json_artifact("data/labels_batches.csv")


def test_load_executive_overview_data_returns_safe_structure(tmp_path: Path) -> None:
    data = load_executive_overview_data(tmp_path)

    assert data["artifact_summary"]["total_count"] == len(EXPECTED_ARTIFACTS)
    assert data["artifact_summary"]["ready_count"] == 0
    assert data["graph"] == {}
    assert data["comparison"]["table"].empty
    assert data["optimization"]["interception_curve"].empty

