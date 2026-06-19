"""Tests for the System Health dashboard view."""

from __future__ import annotations

import importlib
import inspect
import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from dashboard.views.system_health import (
    FORBIDDEN_FILES,
    STAGE_ORDER,
    build_artifact_health_inventory,
    build_artifact_registry,
    build_hash_records,
    build_reproducibility_checklist,
    build_reproducibility_manifest,
    calculate_overall_readiness,
    calculate_pipeline_stage_status,
    compatibility_checks,
    compute_file_hash,
    duplicate_hash_groups,
    file_existence_state,
    filter_inventory,
    health_state_label,
    reject_forbidden_recursive,
    research_readiness_matrix,
    safe_csv_export,
    safe_json_export,
    safety_constraints,
    sanitize_config,
    sanitize_environment_info,
    validate_csv_file,
    validate_json_file,
    validate_pt_metadata,
    validate_relative_path,
    validate_report_path,
    validate_split_ratios,
    validate_sqlite_readonly,
    validate_text_file,
)
from dashboard.data_loader import EXPECTED_ARTIFACTS, load_executive_overview_data


def _inventory_row(stage: str, exists: bool, valid: bool, required: bool = True, path: str = "data/example.csv") -> dict[str, object]:
    return {
        "Category": "Data",
        "Pipeline Stage": stage,
        "Artifact": path,
        "Relative Path": path,
        "Classification": "required_operational" if required else "optional",
        "Required": required,
        "Exists": exists,
        "Readable": exists,
        "Valid": valid,
        "Size": "1 B",
        "Last Modified": "2026-01-01 00:00:00",
        "Validation Message": "test",
        "Kind": "csv",
    }


def test_artifact_registry_includes_required_stages() -> None:
    stages = {artifact["stage"] for artifact in build_artifact_registry()}
    assert set(STAGE_ORDER).issubset(stages)


def test_registry_uses_relative_paths_only() -> None:
    for artifact in build_artifact_registry():
        assert not Path(artifact["relative_path"]).is_absolute()


def test_path_traversal_rejected() -> None:
    with pytest.raises(ValueError, match="traversal"):
        validate_relative_path("../outside.csv")


def test_absolute_path_rejected() -> None:
    with pytest.raises(ValueError, match="Absolute"):
        validate_relative_path("C:/Users/darsh/secret.csv")


def test_allowed_relative_path_accepted() -> None:
    assert validate_relative_path("results/genai_eval.json") == "results/genai_eval.json"


def test_forbidden_files_not_in_registry() -> None:
    paths = {artifact["relative_path"] for artifact in build_artifact_registry()}
    assert paths.isdisjoint(FORBIDDEN_FILES)


def test_missing_file_state(tmp_path: Path) -> None:
    artifact = {"relative_path": "data/missing.csv"}
    state = file_existence_state(tmp_path, artifact)
    assert state["exists"] is False
    assert state["size"] == "Missing"


def test_empty_file_state(tmp_path: Path) -> None:
    path = tmp_path / "README.md"
    path.write_text("", encoding="utf-8")
    result = validate_text_file(path)
    assert result["valid"] is False
    assert "empty" in result["message"]


def test_valid_json(tmp_path: Path) -> None:
    path = tmp_path / "ok.json"
    path.write_text(json.dumps({"project": "PharmaGraph-Integrity"}), encoding="utf-8")
    result = validate_json_file(path, ["project"])
    assert result["valid"] is True


def test_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{bad", encoding="utf-8")
    result = validate_json_file(path)
    assert result["valid"] is False
    assert "Malformed JSON" in result["message"]


def test_json_nan_or_infinity_rejected(tmp_path: Path) -> None:
    path = tmp_path / "nan.json"
    path.write_text('{"value": NaN}', encoding="utf-8")
    result = validate_json_file(path)
    assert result["valid"] is False
    assert "Non-standard" in result["message"]


def test_valid_csv(tmp_path: Path) -> None:
    path = tmp_path / "ok.csv"
    path.write_text("batch_id,score\nB1,0.4\n", encoding="utf-8")
    result = validate_csv_file(path, ["batch_id"], "batch_id", ["score"])
    assert result["valid"] is True


def test_missing_required_csv_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("score\n0.4\n", encoding="utf-8")
    result = validate_csv_file(path, ["batch_id"], None)
    assert result["valid"] is False
    assert "Missing required columns" in result["message"]


def test_duplicate_id_detection(tmp_path: Path) -> None:
    path = tmp_path / "dup.csv"
    path.write_text("batch_id,score\nB1,0.4\nB1,0.5\n", encoding="utf-8")
    result = validate_csv_file(path, ["batch_id"], "batch_id")
    assert result["valid"] is False
    assert "Duplicate batch_id" in result["message"]


def test_forbidden_hidden_label_column_rejection(tmp_path: Path) -> None:
    path = tmp_path / "forbidden.csv"
    path.write_text("batch_id,y_true\nB1,1\n", encoding="utf-8")
    result = validate_csv_file(path, ["batch_id"], None)
    assert result["valid"] is False
    assert "Forbidden" in result["message"]


def test_non_finite_numeric_rejection(tmp_path: Path) -> None:
    path = tmp_path / "inf.csv"
    path.write_text("batch_id,score\nB1,inf\n", encoding="utf-8")
    result = validate_csv_file(path, ["batch_id"], None, ["score"])
    assert result["valid"] is False
    assert "non-finite" in result["message"]


def test_report_manifest_path_validation() -> None:
    assert validate_report_path("results/reports/B1_evidence.json") == "results/reports/B1_evidence.json"
    with pytest.raises(ValueError):
        validate_report_path("results/other/B1_evidence.json")


def test_graph_data_pt_never_deserialized(tmp_path: Path) -> None:
    path = tmp_path / "graph_data.pt"
    path.write_bytes(b"not actually a tensor")
    result = validate_pt_metadata(path)
    assert result["valid"] is True
    assert "not deserialized" in result["message"]
    assert "torch.load" not in inspect.getsource(validate_pt_metadata)


def test_sqlite_health_check_is_read_only(tmp_path: Path) -> None:
    path = tmp_path / "ledger.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE events (id INTEGER)")
    connection.execute("INSERT INTO events VALUES (1)")
    connection.commit()
    connection.close()
    result = validate_sqlite_readonly(path)
    assert result["valid"] is True
    assert result["data"]["tables"][0]["row_count"] == 1


def test_sha256_stable_for_identical_content(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("same", encoding="utf-8")
    first = compute_file_hash(path)["sha256"]
    second = compute_file_hash(path)["sha256"]
    assert first == second


def test_different_content_produces_different_hash(tmp_path: Path) -> None:
    one = tmp_path / "one.txt"
    two = tmp_path / "two.txt"
    one.write_text("one", encoding="utf-8")
    two.write_text("two", encoding="utf-8")
    assert compute_file_hash(one)["sha256"] != compute_file_hash(two)["sha256"]


def test_hashing_size_limit(tmp_path: Path) -> None:
    path = tmp_path / "large.bin"
    path.write_bytes(b"123456")
    result = compute_file_hash(path, size_limit_bytes=3)
    assert result["status"] == "skipped"


def test_duplicate_hash_grouping(tmp_path: Path) -> None:
    one = tmp_path / "one.txt"
    two = tmp_path / "two.txt"
    one.write_text("same", encoding="utf-8")
    two.write_text("same", encoding="utf-8")
    inventory = pd.DataFrame(
        [
            _inventory_row("Dashboard", True, True, True, "one.txt"),
            _inventory_row("Dashboard", True, True, True, "two.txt"),
        ]
    )
    hashes = build_hash_records(tmp_path, inventory)
    groups = duplicate_hash_groups(hashes)
    assert groups == [["one.txt", "two.txt"]]


def test_ready_pipeline_stage() -> None:
    inventory = pd.DataFrame([_inventory_row("Synthetic Data Generation", True, True)])
    status = calculate_pipeline_stage_status(inventory)
    assert status[status["stage"] == "Synthetic Data Generation"].iloc[0]["status"] == "Ready"


def test_partial_pipeline_stage() -> None:
    inventory = pd.DataFrame(
        [
            _inventory_row("Synthetic Data Generation", True, True, True, "one.csv"),
            _inventory_row("Synthetic Data Generation", False, False, True, "two.csv"),
        ]
    )
    status = calculate_pipeline_stage_status(inventory)
    assert status[status["stage"] == "Synthetic Data Generation"].iloc[0]["status"] == "Partial"


def test_missing_pipeline_stage() -> None:
    inventory = pd.DataFrame([_inventory_row("Synthetic Data Generation", False, False)])
    status = calculate_pipeline_stage_status(inventory)
    assert status[status["stage"] == "Synthetic Data Generation"].iloc[0]["status"] == "Missing"


def test_invalid_pipeline_stage() -> None:
    inventory = pd.DataFrame([_inventory_row("Synthetic Data Generation", True, False)])
    status = calculate_pipeline_stage_status(inventory)
    assert status[status["stage"] == "Synthetic Data Generation"].iloc[0]["status"] == "Invalid"


def test_overall_readiness_percentage() -> None:
    inventory = pd.DataFrame(
        [
            _inventory_row("Synthetic Data Generation", True, True, True, "one.csv"),
            _inventory_row("Synthetic Data Generation", False, False, True, "two.csv"),
        ]
    )
    status = calculate_pipeline_stage_status(inventory)
    summary = calculate_overall_readiness(inventory, status)
    assert summary["overall_readiness_percentage"] == 0.5


def test_split_ratios_sum_correctly() -> None:
    result = validate_split_ratios({"splits": {"train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2}})
    assert result["valid"] is True


def test_invalid_split_ratio_detected() -> None:
    result = validate_split_ratios({"splits": {"train_ratio": 0.7, "val_ratio": 0.2, "test_ratio": 0.2}})
    assert result["valid"] is False


def test_configuration_secrets_removed() -> None:
    sanitized = sanitize_config({"genai": {"api_key_env": "SECRET_ENV", "endpoint": "http://localhost"}, "path": "C:/Users/demo/file.txt"})
    assert sanitized["genai"]["api_key_env"] == "<redacted>"
    assert sanitized["path"] == "<local-path>"


def test_absolute_paths_removed_from_environment_display() -> None:
    sanitized = sanitize_environment_info({"hostname": "machine", "username": "user", "python_version": "3.11", "executable_path": "C:/Python/python.exe"})
    assert "hostname" not in sanitized
    assert "username" not in sanitized
    assert "executable_path" not in sanitized
    assert sanitized["python_version"] == "3.11"


def test_reproducibility_checklist() -> None:
    inventory = pd.DataFrame(
        [
            _inventory_row("Baseline Models", True, True, True, "results/baselines.json"),
            _inventory_row("GraphSAGE Risk Engine", True, True, True, "results/gnn_sage.json"),
            _inventory_row("Baseline Models", True, True, True, "results/comparison.json"),
        ]
    )
    config = {
        "project": {"seed": 42},
        "splits": {"train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2},
        "models": {"gnn": {"hidden_dim": 64, "epochs": 200, "learning_rate": 0.001, "dropout": 0.3}},
        "genai": {"mode": "template"},
    }
    summaries = {"results/genai_eval.json": {"controlled_corruption_audit": {"excluded_from_primary_metrics": True}}}
    checklist = build_reproducibility_checklist(config, inventory, summaries)
    assert any(item["Item"] == "Central project seed present" and item["Status"] == "Passed" for item in checklist)


def test_controlled_corruption_exclusion_check() -> None:
    checklist = build_reproducibility_checklist(
        {"project": {"seed": 42}, "splits": {"train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2}, "models": {"gnn": {}}, "genai": {"mode": "template"}},
        pd.DataFrame([_inventory_row("Dashboard", True, True)]),
        {"results/genai_eval.json": {"controlled_corruption_audit": {"excluded_from_primary_metrics": True}}},
    )
    row = next(item for item in checklist if item["Item"] == "Controlled corruptions excluded from primary metrics")
    assert row["Status"] == "Passed"


def test_safety_constraint_list() -> None:
    constraints = safety_constraints()
    assert "Synthetic data only" in constraints
    assert any("not proof" in item for item in constraints)


def test_research_readiness_statuses() -> None:
    matrix = research_readiness_matrix(pd.DataFrame([_inventory_row("Dashboard", True, True, True, "results/comparison_table.csv")]))
    assert set(["Multi-seed experiment", "External validation"]).issubset(set(matrix["Milestone"]))
    assert matrix[matrix["Milestone"] == "Multi-seed experiment"].iloc[0]["Status"] == "Pending"


def test_csv_health_export_excludes_absolute_paths() -> None:
    inventory = pd.DataFrame([_inventory_row("Dashboard", True, True, True, "results/a.json")])
    export = safe_csv_export(inventory)
    assert "Relative Path" in export.columns
    assert not export["Relative Path"].str.contains(r"^[A-Za-z]:|^/", regex=True).any()


def test_json_manifest_excludes_hidden_fields() -> None:
    with pytest.raises(ValueError):
        safe_json_export({"batch_authenticity": "counterfeit"})


def test_missing_optional_artifact_does_not_crash(tmp_path: Path) -> None:
    registry = [{"key": "optional", "display_name": "Optional", "relative_path": "README.md", "category": "Dashboard", "stage": "Dashboard", "required": False, "kind": "text", "classification": "optional"}]
    inventory = build_artifact_health_inventory(tmp_path, registry)
    assert len(inventory) == 1
    assert bool(inventory.iloc[0]["Exists"]) is False


def test_optional_missing_artifact_does_not_reduce_operational_readiness() -> None:
    inventory = pd.DataFrame(
        [
            _inventory_row("Synthetic Data Generation", True, True, True, "data/batches.csv"),
            _inventory_row("Synthetic Data Generation", False, False, False, "data/edges.csv"),
        ]
    )
    status = calculate_pipeline_stage_status(inventory)
    summary = calculate_overall_readiness(inventory, status)

    assert summary["operational_readiness_percentage"] == 1.0
    assert summary["optional_total_artifacts"] == 1
    assert summary["optional_available_artifacts"] == 0


def test_required_missing_artifact_reduces_operational_readiness() -> None:
    inventory = pd.DataFrame(
        [
            _inventory_row("Synthetic Data Generation", True, True, True, "data/batches.csv"),
            _inventory_row("Synthetic Data Generation", False, False, True, "data/events.csv"),
        ]
    )
    status = calculate_pipeline_stage_status(inventory)
    summary = calculate_overall_readiness(inventory, status)

    assert summary["operational_readiness_percentage"] == 0.5
    assert summary["operational_missing_artifacts"] == 1


def test_edges_csv_is_optional_not_fake_required_contract() -> None:
    edge_entry = next(artifact for artifact in build_artifact_registry() if artifact["relative_path"] == "data/edges.csv")

    assert edge_entry["required"] is False
    assert edge_entry["classification"] == "optional"


def test_restricted_localization_per_batch_classification() -> None:
    entry = next(
        artifact
        for artifact in build_artifact_registry()
        if artifact["relative_path"] == "results/localization_per_batch.csv"
    )

    assert entry["classification"] == "restricted_hidden_label"
    assert entry["required"] is False


def test_restricted_artifact_with_hidden_label_is_reported_not_operationally_invalid(tmp_path: Path) -> None:
    path = tmp_path / "results" / "localization_per_batch.csv"
    path.parent.mkdir(parents=True)
    path.write_text("batch_id,true_source_node_id\nB1,W001\n", encoding="utf-8")
    registry = [
        {
            "key": "restricted",
            "display_name": "Restricted",
            "relative_path": "results/localization_per_batch.csv",
            "category": "Localization",
            "stage": "Source Localization",
            "required": False,
            "kind": "csv",
            "classification": "restricted_hidden_label",
        }
    ]

    inventory = build_artifact_health_inventory(tmp_path, registry)

    assert inventory.iloc[0]["Classification"] == "restricted_hidden_label"
    assert bool(inventory.iloc[0]["Valid"]) is True
    assert "excluded from operational readiness" in inventory.iloc[0]["Validation Message"]


def test_restricted_artifact_is_not_exposed_through_operational_loaders(tmp_path: Path) -> None:
    paths = {artifact["relative_path"] for artifact in EXPECTED_ARTIFACTS}
    data = load_executive_overview_data(tmp_path)

    assert "results/localization_per_batch.csv" not in paths
    assert data["localization"]["per_batch"].empty


def test_restricted_artifact_export_does_not_expose_true_source_field(tmp_path: Path) -> None:
    path = tmp_path / "results" / "localization_per_batch.csv"
    path.parent.mkdir(parents=True)
    path.write_text("batch_id,true_source_node_id\nB1,W001\n", encoding="utf-8")
    registry = [
        {
            "key": "restricted",
            "display_name": "Restricted",
            "relative_path": "results/localization_per_batch.csv",
            "category": "Localization",
            "stage": "Source Localization",
            "required": False,
            "kind": "csv",
            "classification": "restricted_hidden_label",
        }
    ]
    inventory = build_artifact_health_inventory(tmp_path, registry)
    export = safe_csv_export(inventory)

    assert "true_source_node_id" not in export.to_csv(index=False)


def test_true_source_protection_remains_active_for_operational_csv(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("batch_id,true_source_node_id\nB1,W001\n", encoding="utf-8")

    result = validate_csv_file(path, ["batch_id"], None)

    assert result["valid"] is False
    assert "Forbidden hidden-label columns" in result["message"]


def test_no_fake_edges_artifact_is_created(tmp_path: Path) -> None:
    registry = [artifact for artifact in build_artifact_registry() if artifact["relative_path"] == "data/edges.csv"]
    build_artifact_health_inventory(tmp_path, registry)

    assert not (tmp_path / "data" / "edges.csv").exists()


def test_system_health_declares_all_five_tabs() -> None:
    from dashboard.views.system_health import render_system_health

    source = inspect.getsource(render_system_health)
    for tab_name in ["Pipeline Readiness", "Artifact Integrity", "Reproducibility", "Environment", "Safety and Limitations"]:
        assert tab_name in source


def test_missing_required_artifact_creates_attention_state() -> None:
    inventory = pd.DataFrame([_inventory_row("Synthetic Data Generation", False, False, True)])
    status = calculate_pipeline_stage_status(inventory)
    readiness = calculate_overall_readiness(inventory, status)
    assert health_state_label(readiness["ready_artifacts"], readiness["total_checked_artifacts"]) == "Incomplete"


def test_filter_inventory() -> None:
    inventory = pd.DataFrame(
        [
            _inventory_row("Dashboard", True, True, True, "results/a.json"),
            _inventory_row("Dashboard", False, False, False, "results/b.json"),
        ]
    )
    filtered = filter_inventory(inventory, readiness="Missing", required="Optional")
    assert filtered["Relative Path"].tolist() == ["results/b.json"]


def test_compatibility_checks_are_sanitized(tmp_path: Path) -> None:
    checks = compatibility_checks(tmp_path)
    assert checks
    assert all("C:\\" not in str(check) for check in checks)


def test_reproducibility_manifest_is_safe(tmp_path: Path) -> None:
    inventory = pd.DataFrame([_inventory_row("Dashboard", True, True, True, "results/a.json")])
    hash_df = pd.DataFrame([{"relative_path": "results/a.json", "hash_status": "missing", "sha256": None, "message": "missing"}])
    config = {"project": {"name": "PharmaGraph-Integrity", "seed": 42}, "splits": {"train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2}}
    manifest = build_reproducibility_manifest(config, inventory, hash_df, [], {})
    assert manifest["project"] == "PharmaGraph-Integrity"
    reject_forbidden_recursive(manifest)


def test_reproducibility_manifest_converts_nan_hash_values() -> None:
    inventory = pd.DataFrame([_inventory_row("Dashboard", True, True, True, "results/a.json")])
    hash_df = pd.DataFrame([{"relative_path": "results/a.json", "hash_status": "skipped", "sha256": float("nan"), "message": "skip"}])
    config = {"project": {"name": "PharmaGraph-Integrity", "seed": 42}, "splits": {"train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2}}

    manifest = build_reproducibility_manifest(config, inventory, hash_df, [], {})
    json_text = safe_json_export(manifest)

    assert "NaN" not in json_text
    assert manifest["artifact_hashes"][0]["hash"]["sha256"] is None


def test_system_health_renderer_imports_through_app() -> None:
    app = importlib.import_module("dashboard.app")
    assert app.render_system_health.__module__ == "dashboard.views.system_health"


def test_system_health_renderer_importable_directly() -> None:
    module = importlib.import_module("dashboard.views.system_health")
    assert callable(module.render_system_health)
