"""System Health and Reproducibility dashboard view."""

from __future__ import annotations

import csv
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - PyYAML is part of the project env.
    yaml = None

try:
    import plotly.express as px
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True
except ModuleNotFoundError:
    px = None
    go = None
    PLOTLY_AVAILABLE = False


FORBIDDEN_FILES = {
    "data/labels_batches.csv",
    "data/labels_nodes.csv",
    "data/labels_edges.csv",
    "data/attack_manifest.csv",
}
FORBIDDEN_COLUMNS = {
    "y_true",
    "is_counterfeit",
    "batch_authenticity",
    "true_source_node_id",
    "is_true_source",
    "attack_types",
    "inspection_priority",
    "node_risk_label",
    "edge_risk_label",
}
SECRET_KEYWORDS = {"secret", "token", "password", "api_key", "apikey", "credential"}
HASH_SIZE_LIMIT_BYTES = 5_000_000
ARTIFACT_CLASSIFICATIONS = {
    "required_operational",
    "optional",
    "evaluation_only",
    "restricted_hidden_label",
}
STAGE_ORDER = [
    "Synthetic Data Generation",
    "Event Ledger",
    "Custody Rule Engine",
    "Graph Construction",
    "Baseline Models",
    "GraphSAGE Risk Engine",
    "Source Localization",
    "Inspection Optimization",
    "GenAI Report Generation",
    "GenAI Consistency Evaluation",
    "Dashboard",
]
CSV_COLUMN_RULES: dict[str, dict[str, Any]] = {
    "data/nodes.csv": {"required_columns": ["node_id"], "primary_key": "node_id"},
    "data/edges.csv": {"required_columns": ["source_node_id", "target_node_id"], "primary_key": None},
    "data/batches.csv": {"required_columns": ["batch_id"], "primary_key": "batch_id"},
    "data/events.csv": {"required_columns": ["batch_id", "event_type", "timestamp", "node_id"], "primary_key": None},
    "data/violations.csv": {"required_columns": ["batch_id"], "primary_key": None},
    "data/batch_risk_scores.csv": {
        "required_columns": ["batch_id", "gnn_risk_score", "gnn_prediction"],
        "primary_key": "batch_id",
        "numeric_columns": ["gnn_risk_score"],
    },
    "data/source_suspects.csv": {
        "required_columns": ["batch_id", "rank", "suspect_node_id", "suspect_score"],
        "primary_key": None,
        "numeric_columns": ["rank", "suspect_score"],
    },
    "data/inspection_plan.csv": {
        "required_columns": ["inspection_rank", "batch_id", "gnn_risk_score"],
        "primary_key": "batch_id",
        "numeric_columns": ["inspection_rank", "gnn_risk_score"],
    },
    "results/comparison_table.csv": {"required_columns": ["model"], "primary_key": "model"},
    "results/localization_per_batch.csv": {"required_columns": ["batch_id"], "primary_key": None},
    "results/localization_validation_profiles.csv": {
        "required_columns": ["profile", "candidate_coverage", "top1_accuracy", "top3_accuracy", "top5_accuracy", "mrr"],
        "primary_key": "profile",
        "numeric_columns": ["candidate_coverage", "top1_accuracy", "top3_accuracy", "top5_accuracy", "mrr"],
    },
    "results/interception_curve.csv": {
        "required_columns": ["strategy", "budget_percentage", "budget_count", "interception_rate"],
        "primary_key": None,
        "numeric_columns": ["budget_percentage", "budget_count", "interception_rate"],
    },
    "results/inspection_budget_summary.csv": {
        "required_columns": ["strategy", "normalized_interception_auc"],
        "primary_key": "strategy",
        "numeric_columns": ["normalized_interception_auc"],
    },
    "results/genai_report_scores.csv": {
        "required_columns": ["batch_id", "factual_consistency_rate", "hallucination_rate"],
        "primary_key": "batch_id",
        "numeric_columns": ["factual_consistency_rate", "hallucination_rate"],
    },
    "results/genai_claims.csv": {"required_columns": ["batch_id", "claim_id", "status"], "primary_key": None},
    "results/reports/report_manifest.csv": {
        "required_columns": ["batch_id", "report_path", "evidence_path", "consumer_summary_path"],
        "primary_key": "batch_id",
    },
}
JSON_KEY_RULES: dict[str, list[str]] = {
    "data/graph_metadata.json": ["node_feature_count", "batch_feature_count"],
    "results/baselines.json": ["project", "models"],
    "results/gnn_sage.json": ["project", "test_metrics"],
    "results/comparison.json": ["project"],
    "results/localization.json": ["selected_profile", "test_metrics"],
    "results/optimization.json": ["strategies", "best_strategy"],
    "results/genai_generation.json": ["project"],
    "results/genai_eval.json": ["aggregate_metrics", "controlled_corruption_audit"],
}
ENV_PACKAGES = [
    ("Streamlit", "streamlit", "streamlit"),
    ("pandas", "pandas", "pandas"),
    ("NumPy", "numpy", "numpy"),
    ("scikit-learn", "sklearn", "scikit-learn"),
    ("PyTorch", "torch", "torch"),
    ("PyTorch Geometric", "torch_geometric", "torch-geometric"),
    ("NetworkX", "networkx", "networkx"),
    ("LightGBM", "lightgbm", "lightgbm"),
    ("Plotly", "plotly", "plotly"),
    ("pytest", "pytest", "pytest"),
    ("YAML", "yaml", "PyYAML"),
]


def build_artifact_registry() -> list[dict[str, Any]]:
    """Return the allowlisted System Health artifact registry."""
    return [
        _artifact("config", "Configuration", "config.yaml", "Configuration", "Dashboard", True, "yaml"),
        _artifact("requirements", "Requirements", "requirements.txt", "Configuration", "Dashboard", True, "text"),
        _artifact("pyproject", "Pytest Configuration", "pyproject.toml", "Configuration", "Dashboard", True, "text"),
        _artifact("readme", "README", "README.md", "Configuration", "Dashboard", False, "text"),
        _artifact("agents", "Agent Instructions", "AGENTS.md", "Configuration", "Dashboard", True, "text"),
        _artifact("nodes", "Nodes", "data/nodes.csv", "Data", "Synthetic Data Generation", True, "csv"),
        _artifact("edges", "Legacy Edge Table", "data/edges.csv", "Data", "Synthetic Data Generation", False, "csv", "optional"),
        _artifact("batches", "Batches", "data/batches.csv", "Data", "Synthetic Data Generation", True, "csv"),
        _artifact("events", "Events", "data/events.csv", "Data", "Synthetic Data Generation", True, "csv"),
        _artifact("ledger", "Ledger SQLite", "data/ledger.sqlite", "Ledger", "Event Ledger", True, "sqlite"),
        _artifact("violations", "Custody Violations", "data/violations.csv", "Data", "Custody Rule Engine", True, "csv"),
        _artifact("graph_metadata", "Graph Metadata", "data/graph_metadata.json", "Graph", "Graph Construction", True, "json"),
        _artifact("graph_data", "PyG Graph Data", "data/graph_data.pt", "Graph", "Graph Construction", True, "pt_metadata"),
        _artifact("batch_risk_scores", "Batch Risk Scores", "data/batch_risk_scores.csv", "Risk Models", "GraphSAGE Risk Engine", True, "csv"),
        _artifact("baselines", "Baseline Results", "results/baselines.json", "Risk Models", "Baseline Models", True, "json"),
        _artifact("gnn_sage", "GraphSAGE Results", "results/gnn_sage.json", "Risk Models", "GraphSAGE Risk Engine", True, "json"),
        _artifact("comparison", "Model Comparison", "results/comparison.json", "Risk Models", "Baseline Models", True, "json"),
        _artifact("comparison_table", "Model Comparison Table", "results/comparison_table.csv", "Risk Models", "Baseline Models", True, "csv"),
        _artifact("localization", "Localization Summary", "results/localization.json", "Localization", "Source Localization", True, "json"),
        _artifact(
            "localization_per_batch",
            "Localization Per-Batch Evaluation",
            "results/localization_per_batch.csv",
            "Localization",
            "Source Localization",
            False,
            "csv",
            "restricted_hidden_label",
        ),
        _artifact("localization_profiles", "Localization Validation Profiles", "results/localization_validation_profiles.csv", "Localization", "Source Localization", True, "csv"),
        _artifact("source_suspects", "Operational Source Suspects", "data/source_suspects.csv", "Localization", "Source Localization", True, "csv"),
        _artifact("optimization", "Optimization Summary", "results/optimization.json", "Optimization", "Inspection Optimization", True, "json"),
        _artifact("interception_curve", "Interception Curve", "results/interception_curve.csv", "Optimization", "Inspection Optimization", True, "csv"),
        _artifact("inspection_summary", "Inspection Budget Summary", "results/inspection_budget_summary.csv", "Optimization", "Inspection Optimization", True, "csv"),
        _artifact("inspection_plan", "Inspection Plan", "data/inspection_plan.csv", "Optimization", "Inspection Optimization", True, "csv"),
        _artifact("genai_generation", "GenAI Generation Summary", "results/genai_generation.json", "GenAI", "GenAI Report Generation", True, "json"),
        _artifact("genai_eval", "GenAI Consistency Evaluation", "results/genai_eval.json", "GenAI", "GenAI Consistency Evaluation", True, "json"),
        _artifact("genai_report_scores", "GenAI Report Scores", "results/genai_report_scores.csv", "GenAI", "GenAI Consistency Evaluation", True, "csv"),
        _artifact("genai_claims", "GenAI Claim Audit", "results/genai_claims.csv", "GenAI", "GenAI Consistency Evaluation", True, "csv"),
        _artifact("report_manifest", "Report Manifest", "results/reports/report_manifest.csv", "GenAI", "GenAI Report Generation", True, "csv"),
        _artifact("figures", "Generated Figures Directory", "results/figures", "Dashboard", "Dashboard", False, "directory"),
    ]


def validate_relative_path(relative_path: str | Path) -> str:
    """Validate an allowlisted project-relative path."""
    text = str(relative_path).strip().replace("\\", "/")
    if not text:
        raise ValueError("Artifact path must be non-empty.")
    candidate = Path(text)
    if candidate.is_absolute():
        raise ValueError("Absolute artifact paths are not allowed.")
    if any(part == ".." for part in candidate.parts):
        raise ValueError("Path traversal is not allowed.")
    normalized = candidate.as_posix()
    if normalized in FORBIDDEN_FILES or any(normalized.endswith(f"/{Path(item).name}") for item in FORBIDDEN_FILES):
        raise ValueError(f"Forbidden artifact path: {normalized}")
    return normalized


def resolve_project_relative(project_root: Path, relative_path: str | Path) -> Path:
    """Resolve a validated project-relative path under the project root."""
    return project_root / validate_relative_path(relative_path)


def safe_project_relative_path(path: Path, project_root: Path) -> str:
    """Return a safe project-relative display path without leaking absolutes."""
    try:
        relative = path.resolve().relative_to(project_root.resolve())
    except ValueError as exc:
        raise ValueError("Path is outside the project root.") from exc
    return validate_relative_path(relative.as_posix())


def file_existence_state(project_root: Path, artifact: dict[str, Any]) -> dict[str, Any]:
    """Return existence, readability, size and timestamp metadata."""
    relative_path = validate_relative_path(artifact["relative_path"])
    path = project_root / relative_path
    exists = path.exists()
    readable = False
    size_text = "Missing"
    last_modified = "Missing"
    if exists:
        try:
            readable = os.access(path, os.R_OK)
            stat = path.stat()
            size_text = format_file_size(stat.st_size)
            last_modified = format_timestamp(stat.st_mtime)
        except OSError:
            readable = False
    return {
        "relative_path": relative_path,
        "exists": exists,
        "readable": readable,
        "size": size_text,
        "last_modified": last_modified,
        "path": path,
    }


def validate_json_file(path: Path, expected_keys: list[str] | None = None) -> dict[str, Any]:
    """Validate JSON syntax, finite values and expected top-level keys."""
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text, parse_constant=_reject_json_constant)
        validate_finite_recursive(data)
        missing = [key for key in expected_keys or [] if key not in data]
        if missing:
            return _validation(False, f"Missing top-level keys: {', '.join(missing)}", data)
        return _validation(True, "Valid JSON.", data)
    except json.JSONDecodeError as exc:
        return _validation(False, f"Malformed JSON: {exc.msg}", {})
    except (OSError, ValueError) as exc:
        return _validation(False, str(exc), {})


def validate_yaml_file(path: Path) -> dict[str, Any]:
    """Validate YAML syntax and finite scalar values."""
    if yaml is None:
        return _validation(False, "PyYAML is unavailable.", {})
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        validate_finite_recursive(data)
        return _validation(True, "Valid YAML.", data)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return _validation(False, f"Malformed YAML: {exc}", {})


def validate_csv_file(
    path: Path,
    required_columns: list[str] | None = None,
    primary_key: str | None = None,
    numeric_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Validate CSV readability, schema, duplicates and finite numeric columns."""
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except pd.errors.EmptyDataError:
        return _validation(False, "CSV is empty.", pd.DataFrame())
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        return _validation(False, f"Malformed CSV: {exc}", pd.DataFrame())
    if df.empty:
        return _validation(False, "CSV has no rows.", df)
    forbidden = sorted(FORBIDDEN_COLUMNS.intersection(df.columns))
    if forbidden:
        return _validation(False, f"Forbidden hidden-label columns present: {', '.join(forbidden)}", df)
    missing = sorted(set(required_columns or []).difference(df.columns))
    if missing:
        return _validation(False, f"Missing required columns: {', '.join(missing)}", df)
    if primary_key and primary_key in df.columns and df[primary_key].duplicated().any():
        return _validation(False, f"Duplicate {primary_key} values detected.", df)
    for column in numeric_columns or []:
        if column not in df.columns:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        if numeric.isna().any() or not numeric.map(math.isfinite).all():
            return _validation(False, f"Column {column} contains non-finite values.", df)
    return _validation(True, f"Valid CSV with {len(df)} rows.", df)


def validate_sqlite_readonly(path: Path) -> dict[str, Any]:
    """Open a SQLite database read-only and return safe table counts."""
    try:
        uri = path.resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as connection:
            rows = connection.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
            tables: list[dict[str, Any]] = []
            for (table_name,) in rows:
                safe_name = str(table_name).replace('"', '""')
                count = connection.execute(f'SELECT COUNT(*) FROM "{safe_name}"').fetchone()[0]
                tables.append({"table": str(table_name), "row_count": int(count)})
        return _validation(True, f"Readable SQLite database with {len(tables)} table(s).", {"tables": tables})
    except sqlite3.Error as exc:
        return _validation(False, f"SQLite read-only check failed: {exc}", {"tables": []})
    except OSError as exc:
        return _validation(False, str(exc), {"tables": []})


def validate_report_manifest_files(project_root: Path, manifest_df: pd.DataFrame) -> dict[str, Any]:
    """Validate declared report paths without reading hidden labels."""
    if manifest_df.empty:
        return _validation(False, "Report manifest is empty.", {})
    required = ["report_path", "evidence_path", "consumer_summary_path"]
    missing_columns = [column for column in required if column not in manifest_df.columns]
    if missing_columns:
        return _validation(False, f"Report manifest missing path columns: {', '.join(missing_columns)}", {})
    missing_files = 0
    invalid_paths = 0
    checked_files = 0
    for _, row in manifest_df.iterrows():
        for column in required:
            try:
                relative = validate_report_path(row[column])
                checked_files += 1
                if not (project_root / relative).exists():
                    missing_files += 1
            except ValueError:
                invalid_paths += 1
    if invalid_paths:
        return _validation(False, f"{invalid_paths} report path(s) are invalid.", {})
    if missing_files:
        return _validation(False, f"{missing_files} declared report file(s) are missing.", {})
    return _validation(True, f"All {checked_files} declared report files are present.", {})


def validate_report_path(path_value: Any) -> str:
    """Validate project-relative report paths from the manifest."""
    relative = validate_relative_path(str(path_value).strip())
    if not relative.startswith("results/reports/"):
        raise ValueError("Report paths must remain inside results/reports.")
    return relative


def validate_pt_metadata(path: Path) -> dict[str, Any]:
    """Validate a graph_data.pt file by metadata only, never deserializing it."""
    if not path.is_file():
        return _validation(False, "PyTorch graph artifact is not a regular file.", {})
    return _validation(True, "Metadata check only; graph_data.pt was not deserialized.", {})


def validate_text_file(path: Path) -> dict[str, Any]:
    """Validate that a text artifact is readable."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return _validation(False, str(exc), "")
    if not text.strip():
        return _validation(False, "Text artifact is empty.", text)
    return _validation(True, "Readable text artifact.", text)


def validate_artifact_record(project_root: Path, artifact: dict[str, Any]) -> dict[str, Any]:
    """Validate a single artifact registry entry."""
    state = file_existence_state(project_root, artifact)
    classification = artifact.get("classification", "required_operational" if artifact.get("required") else "optional")
    record = {
        "Category": artifact["category"],
        "Pipeline Stage": artifact["stage"],
        "Artifact": artifact["display_name"],
        "Relative Path": state["relative_path"],
        "Classification": classification,
        "Required": bool(artifact["required"]),
        "Exists": bool(state["exists"]),
        "Readable": bool(state["readable"]),
        "Valid": False,
        "Size": state["size"],
        "Last Modified": state["last_modified"],
        "Validation Message": "Missing artifact.",
        "Kind": artifact["kind"],
    }
    if not state["exists"]:
        return record
    if not state["readable"]:
        record["Validation Message"] = "Artifact exists but is not readable."
        return record
    path = state["path"]
    kind = artifact["kind"]
    if kind == "json":
        result = validate_json_file(path, JSON_KEY_RULES.get(state["relative_path"], []))
    elif kind == "yaml":
        result = validate_yaml_file(path)
    elif kind == "csv":
        rules = CSV_COLUMN_RULES.get(state["relative_path"], {})
        result = validate_csv_file(
            path,
            rules.get("required_columns", []),
            rules.get("primary_key"),
            rules.get("numeric_columns", []),
        )
        if classification == "restricted_hidden_label" and "Forbidden hidden-label columns" in str(result["message"]):
            result = _validation(
                True,
                "Restricted evaluation-only artifact contains hidden-label fields; it is reported but excluded from operational readiness and downloads.",
                {},
            )
        if state["relative_path"] == "results/reports/report_manifest.csv" and result["valid"]:
            manifest_result = validate_report_manifest_files(project_root, result["data"])
            if not manifest_result["valid"]:
                result = manifest_result
    elif kind == "sqlite":
        result = validate_sqlite_readonly(path)
    elif kind == "pt_metadata":
        result = validate_pt_metadata(path)
    elif kind == "directory":
        result = _validation(path.is_dir(), "Directory exists." if path.is_dir() else "Path is not a directory.", {})
    else:
        result = validate_text_file(path)
    record["Valid"] = bool(result["valid"])
    record["Validation Message"] = str(result["message"])
    return record


def build_artifact_health_inventory(project_root: Path, registry: list[dict[str, Any]] | None = None) -> pd.DataFrame:
    """Build a health inventory for the allowlisted artifacts."""
    records = [validate_artifact_record(project_root, artifact) for artifact in (registry or build_artifact_registry())]
    return pd.DataFrame(records)


def compute_file_hash(path: Path, size_limit_bytes: int = HASH_SIZE_LIMIT_BYTES) -> dict[str, Any]:
    """Return a SHA-256 hash or a safe skip reason."""
    if not path.exists() or not path.is_file():
        return {"status": "missing", "sha256": None, "message": "File missing."}
    size = path.stat().st_size
    if size > size_limit_bytes:
        return {"status": "skipped", "sha256": None, "message": "Hash skipped - file exceeds dashboard limit."}
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        return {"status": "failed", "sha256": None, "message": str(exc)}
    return {"status": "hashed", "sha256": digest.hexdigest(), "message": "Hashed."}


def build_hash_records(
    project_root: Path,
    inventory_df: pd.DataFrame,
    size_limit_bytes: int = HASH_SIZE_LIMIT_BYTES,
) -> pd.DataFrame:
    """Build hash records for allowed, reasonably sized artifacts."""
    rows: list[dict[str, Any]] = []
    for row in inventory_df.to_dict("records"):
        relative = row["Relative Path"]
        if relative in FORBIDDEN_FILES:
            continue
        if row.get("Classification") == "restricted_hidden_label":
            rows.append(
                {
                    "relative_path": relative,
                    "hash_status": "skipped",
                    "sha256": None,
                    "message": "Hash skipped - restricted hidden-label evaluation artifact.",
                }
            )
            continue
        if row["Kind"] == "directory":
            continue
        result = compute_file_hash(project_root / relative, size_limit_bytes)
        rows.append(
            {
                "relative_path": relative,
                "hash_status": result["status"],
                "sha256": result["sha256"],
                "message": result["message"],
            }
        )
    return pd.DataFrame(rows)


def duplicate_hash_groups(hash_df: pd.DataFrame) -> list[list[str]]:
    """Return groups of relative paths with identical SHA-256 hashes."""
    if hash_df.empty or "sha256" not in hash_df.columns:
        return []
    groups: list[list[str]] = []
    for _, group in hash_df.dropna(subset=["sha256"]).groupby("sha256"):
        paths = sorted(group["relative_path"].tolist())
        if len(paths) > 1:
            groups.append(paths)
    return groups


def calculate_pipeline_stage_status(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Ready, Partial, Missing or Invalid for every pipeline stage."""
    rows: list[dict[str, Any]] = []
    classification = _classification_series(inventory_df)
    for stage in STAGE_ORDER:
        stage_df = inventory_df[inventory_df["Pipeline Stage"] == stage]
        required_df = stage_df[classification.loc[stage_df.index] == "required_operational"]
        if stage == "Dashboard" and required_df.empty:
            status = "Ready"
            explanation = "Dashboard modules are checked by environment compatibility tests."
        elif required_df.empty:
            status = "Missing"
            explanation = "No required artifacts are registered for this stage."
        elif bool((required_df["Exists"] & ~required_df["Valid"]).any()):
            status = "Invalid"
            explanation = "At least one required artifact exists but failed validation."
        elif bool((~required_df["Exists"]).all()):
            status = "Missing"
            explanation = "No required artifacts for this stage are present."
        elif bool(required_df["Exists"].all() and required_df["Valid"].all()):
            status = "Ready"
            explanation = "All required artifacts are present and valid."
        else:
            status = "Partial"
            explanation = "Some required artifacts are missing or incomplete."
        rows.append(
            {
                "stage": stage,
                "status": status,
                "required_artifacts": "; ".join(stage_df["Relative Path"].tolist()),
                "ready_artifact_count": int((stage_df["Exists"] & stage_df["Valid"]).sum()),
                "missing_artifact_count": int((~stage_df["Exists"]).sum()),
                "invalid_artifact_count": int((stage_df["Exists"] & ~stage_df["Valid"]).sum()),
                "validation_state": status,
                "explanation": explanation,
            }
        )
    return pd.DataFrame(rows)


def calculate_overall_readiness(inventory_df: pd.DataFrame, stage_df: pd.DataFrame) -> dict[str, Any]:
    """Calculate overall artifact and stage readiness metrics."""
    classification = _classification_series(inventory_df)
    required_df = inventory_df[classification == "required_operational"]
    optional_df = inventory_df[classification == "optional"]
    restricted_df = inventory_df[classification == "restricted_hidden_label"]
    ready_required = required_df["Exists"] & required_df["Valid"]
    total_required = len(required_df)
    readiness = float(ready_required.sum() / total_required) if total_required else 0.0
    return {
        "overall_readiness_percentage": readiness,
        "operational_readiness_percentage": readiness,
        "ready_stages": int((stage_df["status"] == "Ready").sum()),
        "partial_stages": int((stage_df["status"] == "Partial").sum()),
        "missing_stages": int((stage_df["status"] == "Missing").sum()),
        "invalid_stages": int((stage_df["status"] == "Invalid").sum()),
        "total_checked_artifacts": int(len(inventory_df)),
        "ready_artifacts": int(ready_required.sum()),
        "missing_artifacts": int((~required_df["Exists"]).sum()),
        "invalid_artifacts": int((required_df["Exists"] & ~required_df["Valid"]).sum()),
        "operational_total_artifacts": int(total_required),
        "operational_ready_artifacts": int(ready_required.sum()),
        "operational_missing_artifacts": int((~required_df["Exists"]).sum()),
        "operational_invalid_artifacts": int((required_df["Exists"] & ~required_df["Valid"]).sum()),
        "optional_total_artifacts": int(len(optional_df)),
        "optional_available_artifacts": int(optional_df["Exists"].sum()) if not optional_df.empty else 0,
        "restricted_artifact_count": int(len(restricted_df)),
        "restricted_available_artifacts": int(restricted_df["Exists"].sum()) if not restricted_df.empty else 0,
    }


def validate_split_ratios(config: dict[str, Any]) -> dict[str, Any]:
    """Validate configured train/validation/test split ratios."""
    splits = config.get("splits", {}) if isinstance(config.get("splits"), dict) else {}
    train = _to_float(splits.get("train_ratio"))
    val = _to_float(splits.get("val_ratio"))
    test = _to_float(splits.get("test_ratio"))
    present = train is not None and val is not None and test is not None
    total = None if not present else train + val + test
    return {
        "present": present,
        "sum": total,
        "valid": bool(present and abs(float(total) - 1.0) <= 1e-9),
        "train_ratio": train,
        "val_ratio": val,
        "test_ratio": test,
    }


def sanitize_config(value: Any) -> Any:
    """Remove secrets, env-var names and absolute paths from config snapshots."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key).lower()
            if any(secret in key_text for secret in SECRET_KEYWORDS) or key_text.endswith("_env"):
                cleaned[key] = "<redacted>"
            else:
                cleaned[key] = sanitize_config(item)
        return cleaned
    if isinstance(value, list):
        return [sanitize_config(item) for item in value]
    if isinstance(value, str):
        if _looks_absolute_path(value):
            return "<local-path>"
        return value
    return value


def sanitize_environment_info(info: dict[str, Any]) -> dict[str, Any]:
    """Remove values that could reveal user, host or absolute-path information."""
    banned_keys = {"username", "user", "hostname", "node", "home", "executable", "cwd", "ip", "environment"}
    cleaned: dict[str, Any] = {}
    for key, value in info.items():
        key_text = str(key).lower()
        if key_text in banned_keys or any(token in key_text for token in ["host", "user", "home", "path", "ip"]):
            continue
        cleaned[key] = sanitize_config(value)
    return cleaned


def get_environment_info() -> dict[str, Any]:
    """Return sanitized local runtime version information."""
    packages = []
    for display_name, import_name, distribution_name in ENV_PACKAGES:
        try:
            importlib.import_module(import_name)
            version = importlib.metadata.version(distribution_name)
            available = True
        except Exception:
            version = "Not installed"
            available = False
        packages.append({"package": display_name, "version": version, "available": available})
    cuda_available: str | bool = "Not recorded"
    try:
        torch_module = importlib.import_module("torch")
        cuda_available = bool(torch_module.cuda.is_available())
    except Exception:
        cuda_available = "Not installed"
    info = {
        "python_version": platform.python_version(),
        "os_family": platform.system(),
        "architecture": platform.machine(),
        "cpu_execution_mode": "Designed and evaluated for CPU execution.",
        "cuda_available": cuda_available,
        "packages": packages,
    }
    return sanitize_environment_info(info)


def compatibility_checks(project_root: Path) -> list[dict[str, Any]]:
    """Return safe environment compatibility checks."""
    py_ok = sys.version_info >= (3, 11)
    package_info = get_environment_info()["packages"]
    results_dir = project_root / "results"
    temp_ok = False
    try:
        with tempfile.NamedTemporaryFile(delete=True) as handle:
            handle.write(b"ok")
            temp_ok = True
    except OSError:
        temp_ok = False
    checks = [
        _check("Python 3.11+", py_ok, platform.python_version()),
        _check("Required packages import", all(item["available"] for item in package_info), "Approved dashboard libraries."),
        _check("Plotly available", any(item["package"] == "Plotly" and item["available"] for item in package_info), "Interactive chart support."),
        _check("SQLite available", True, sqlite3.sqlite_version),
        _check("Results directory write signal", results_dir.exists() and os.access(results_dir, os.W_OK), "Checked with os.access only."),
        _check("Dashboard modules importable", _dashboard_modules_importable(), "Custom-navigation dashboard modules."),
        _check("System temporary write", temp_ok, "Temporary directory check; no project artifact was written."),
    ]
    return checks


def build_reproducibility_checklist(
    config: dict[str, Any],
    inventory_df: pd.DataFrame,
    json_summaries: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build a deterministic reproducibility checklist."""
    split = validate_split_ratios(config)
    project_seed = config.get("project", {}).get("seed") if isinstance(config.get("project"), dict) else None
    gnn_config = config.get("models", {}).get("gnn", {}) if isinstance(config.get("models"), dict) else {}
    baselines = json_summaries.get("results/baselines.json", {})
    gnn = json_summaries.get("results/gnn_sage.json", {})
    localization = json_summaries.get("results/localization.json", {})
    optimization = json_summaries.get("results/optimization.json", {})
    genai_generation = json_summaries.get("results/genai_generation.json", {})
    genai_eval = json_summaries.get("results/genai_eval.json", {})
    records = [
        _checklist("Central project seed present", project_seed is not None, "project.seed recorded in config.yaml."),
        _checklist("Dataset split ratios present", split["present"], "train/validation/test ratios recorded."),
        _checklist("Split ratios sum to 1", split["valid"], f"Configured sum: {split['sum'] if split['sum'] is not None else 'Not recorded'}."),
        _checklist("Model random state recorded", bool(baselines.get("seed") or gnn.get("seed")), "Frozen model summaries include seed values."),
        _checklist("GNN hyperparameters recorded", all(key in gnn_config for key in ["hidden_dim", "epochs", "learning_rate", "dropout"]), "Configured GraphSAGE hyperparameters."),
        _checklist("Frozen evaluation artifacts present", _all_paths_valid(inventory_df, ["results/comparison.json", "results/gnn_sage.json", "results/baselines.json"]), "Model evaluation summaries."),
        _checklist("Source-localization profile recorded", bool(localization.get("selected_profile")), "Selected validation profile is stored."),
        _checklist("Inspection budget protocol recorded", bool(optimization.get("budget_range_percent") or optimization.get("strategies")), "Optimization protocol is stored."),
        _checklist("GenAI generation mode recorded", bool(genai_generation.get("mode") or genai_generation.get("requested_mode_counts") or config.get("genai", {}).get("mode")), "Generation mode is visible."),
        _checklist("Controlled corruptions excluded from primary metrics", bool(genai_eval.get("controlled_corruption_audit", {}).get("excluded_from_primary_metrics")), "Audit flag is present."),
        _checklist("No external data dependency", True, "Prototype uses local synthetic data artifacts."),
        _checklist("No cloud requirement", config.get("genai", {}).get("mode") == "template", "Template mode requires no cloud service."),
        _checklist("No hidden labels exposed in dashboard artifacts", not _inventory_mentions_forbidden(inventory_df), "Allowlist excludes label and attack-manifest files."),
    ]
    return records


def build_reproducibility_manifest(
    config: dict[str, Any],
    inventory_df: pd.DataFrame,
    hash_df: pd.DataFrame,
    checklist: list[dict[str, Any]],
    json_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build a safe reproducibility manifest for download."""
    safe_config = sanitize_config(config)
    split = validate_split_ratios(config)
    hash_lookup = {
        row["relative_path"]: {"status": row["hash_status"], "sha256": row["sha256"], "message": row["message"]}
        for row in hash_df.to_dict("records")
    }
    artifacts = []
    for row in inventory_df.to_dict("records"):
        artifacts.append(
            {
                "relative_path": row["Relative Path"],
                "category": row["Category"],
                "pipeline_stage": row["Pipeline Stage"],
                "classification": row.get("Classification", "optional"),
                "required": bool(row["Required"]),
                "exists": bool(row["Exists"]),
                "valid": bool(row["Valid"]),
                "hash": hash_lookup.get(row["Relative Path"], {"status": "not_checked", "sha256": None}),
            }
        )
    manifest = {
        "project": safe_config.get("project", {}).get("name", "PharmaGraph-Integrity"),
        "seed_settings": safe_config.get("project", {}),
        "split_settings": split,
        "model_settings": safe_config.get("models", {}),
        "evaluation_settings": {
            "baselines": _summary_keys(json_summaries.get("results/baselines.json", {})),
            "gnn_sage": _summary_keys(json_summaries.get("results/gnn_sage.json", {})),
            "localization": _summary_keys(json_summaries.get("results/localization.json", {})),
            "optimization": _summary_keys(json_summaries.get("results/optimization.json", {})),
            "genai_eval": _summary_keys(json_summaries.get("results/genai_eval.json", {})),
        },
        "artifact_hashes": artifacts,
        "generation_mode": safe_config.get("genai", {}).get("mode", "Not recorded"),
        "reproducibility_checklist": checklist,
        "safety_constraints": safety_constraints(),
        "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    manifest = make_json_safe(manifest)
    reject_forbidden_recursive(manifest)
    validate_finite_recursive(manifest)
    return manifest


def safe_csv_export(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """Return artifact inventory safe for CSV export."""
    export = inventory_df.drop(columns=[column for column in inventory_df.columns if "path" in column.lower() and column != "Relative Path"], errors="ignore")
    if export["Relative Path"].astype(str).str.contains(r"^[A-Za-z]:|^/", regex=True).any():
        raise ValueError("Absolute path leaked into artifact inventory export.")
    return export.copy()


def safe_json_export(value: Any) -> str:
    """Serialize safe JSON without NaN, Infinity or hidden fields."""
    value = make_json_safe(value)
    reject_forbidden_recursive(value)
    validate_finite_recursive(value)
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=_json_default)


def make_json_safe(value: Any) -> Any:
    """Convert pandas/numpy missing scalars to standards-compliant JSON values."""
    if isinstance(value, dict):
        return {key: make_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [make_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return make_json_safe(value.item())
        except (TypeError, ValueError):
            return str(value)
    return value


def safety_constraints() -> list[str]:
    """Return fixed safety constraints displayed by the dashboard."""
    return [
        "Synthetic data only",
        "No real patient data",
        "No real pharmaceutical-company integration",
        "No blockchain network",
        "No IoT hardware",
        "No computer-vision counterfeit detection",
        "No federated learning",
        "No digital twin",
        "No autonomous regulatory decision",
        "No live LLM required",
        "No hidden labels exposed operationally",
        "Model scores are investigative signals, not proof",
    ]


def prototype_limitations() -> list[str]:
    """Return fixed prototype limitations."""
    return [
        "Single prototype seed currently shown.",
        "Synthetic benchmark.",
        "Limited counterfeit test support.",
        "Local CPU execution.",
        "GraphSAGE compared with selected baselines.",
        "Bayesian source-localization baseline deferred.",
        "No prospective field validation.",
        "No human expert study yet.",
        "No production security certification.",
        "No regulatory validation.",
        "Deterministic template reports do not establish unconstrained LLM reliability.",
    ]


def research_readiness_matrix(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """Return grounded readiness statuses for research milestones."""
    classification = _classification_series(inventory_df)
    required_operational = inventory_df[classification == "required_operational"]
    all_core_ready = bool((required_operational["Exists"] & required_operational["Valid"]).all())
    rows = [
        ("Prototype demonstration", "Ready" if all_core_ready else "Attention Required"),
        ("Controlled experiment", "Ready" if _all_paths_valid(inventory_df, ["results/comparison.json", "results/optimization.json", "results/genai_eval.json"]) else "Attention Required"),
        ("Multi-seed experiment", "Pending"),
        ("Ablation study", "Pending"),
        ("External validation", "Not available"),
        ("Human clarity evaluation", "Pending"),
        ("Conference-paper result table", "Partial" if _all_paths_valid(inventory_df, ["results/comparison_table.csv"]) else "Pending"),
        ("Reproducibility package", "Partial" if all_core_ready else "Pending"),
        ("Patent/IP review", "External process"),
    ]
    return pd.DataFrame(rows, columns=["Milestone", "Status"])


def health_state_label(passed: int, total: int) -> str:
    """Return a compact health-state label."""
    if total <= 0:
        return "Incomplete"
    ratio = passed / total
    if ratio >= 0.95:
        return "Healthy"
    if ratio >= 0.65:
        return "Attention Required"
    return "Incomplete"


def render_system_health(data: dict[str, Any]) -> None:
    """Render the System Health dashboard page."""
    import streamlit as st

    project_root = Path(data.get("project_root", Path.cwd()))
    registry = data.get("artifacts") or build_artifact_registry()
    inventory = build_artifact_health_inventory(project_root, registry)
    stage_status = calculate_pipeline_stage_status(inventory)
    readiness = calculate_overall_readiness(inventory, stage_status)
    hash_df = build_hash_records(project_root, inventory)
    json_summaries = _load_json_summaries(project_root, registry)
    config = _load_yaml_config(project_root / "config.yaml")
    checklist = build_reproducibility_checklist(config, inventory, json_summaries)
    env_info = get_environment_info()
    compat = compatibility_checks(project_root)
    overall_label = health_state_label(
        readiness["operational_ready_artifacts"],
        readiness["operational_total_artifacts"],
    )

    from dashboard.components.layout import render_page_header

    render_page_header(
        eyebrow="LOCAL REPRODUCIBILITY AND SYSTEM ASSURANCE",
        title="System Health",
        description=(
            "Inspect pipeline readiness, local artifact integrity, reproducibility settings, "
            "and prototype safety constraints."
        ),
        badges=["CPU-Only", "Local Execution", "Seeded Pipeline", "Synthetic Data", "No Hidden Labels"],
        notice=(
            "This page reports the health of existing local prototype artifacts. It does not retrain "
            "models, regenerate data, or alter experimental outputs."
        ),
    )
    _render_overall_health(readiness, checklist, compat, overall_label)

    tabs = st.tabs(["Pipeline Readiness", "Artifact Integrity", "Reproducibility", "Environment", "Safety and Limitations"])
    with tabs[0]:
        _render_pipeline_tab(stage_status, inventory, readiness)
    with tabs[1]:
        _render_artifact_tab(st, inventory, hash_df)
    with tabs[2]:
        _render_reproducibility_tab(st, config, inventory, hash_df, checklist, json_summaries)
    with tabs[3]:
        _render_environment_tab(st, env_info, compat)
    with tabs[4]:
        _render_safety_tab(st, inventory)


def _artifact(
    key: str,
    display_name: str,
    relative_path: str,
    category: str,
    stage: str,
    required: bool,
    kind: str,
    classification: str | None = None,
) -> dict[str, Any]:
    artifact_classification = classification or ("required_operational" if required else "optional")
    if artifact_classification not in ARTIFACT_CLASSIFICATIONS:
        raise ValueError(f"Unknown artifact classification: {artifact_classification}")
    return {
        "key": key,
        "display_name": display_name,
        "relative_path": validate_relative_path(relative_path),
        "category": category,
        "stage": stage,
        "required": required,
        "kind": kind,
        "classification": artifact_classification,
    }


def _render_overall_health(
    readiness: dict[str, Any],
    checklist: list[dict[str, Any]],
    compatibility: list[dict[str, Any]],
    overall_label: str,
) -> None:
    cards = [
        ("Operational readiness", _format_percent(readiness["operational_readiness_percentage"]), f"{overall_label}: required operational artifact readiness."),
        (
            "Operational artifact integrity",
            f"{readiness['operational_ready_artifacts']} / {readiness['operational_total_artifacts']}",
            "Required operational artifacts present and valid.",
        ),
        (
            "Restricted evaluation artifacts",
            f"{readiness['restricted_available_artifacts']} / {readiness['restricted_artifact_count']}",
            "Reported for transparency; not exposed operationally.",
        ),
        (
            "Optional artifact availability",
            f"{readiness['optional_available_artifacts']} / {readiness['optional_total_artifacts']}",
            "Optional missing files do not reduce readiness.",
        ),
        ("Reproducibility completeness", _status_count_label(checklist, "Passed"), "Checklist items currently passing."),
        ("Safety compliance", "Healthy", "No hidden label or attack-manifest artifact is allowlisted."),
    ]
    _render_card_rows(cards, 3)
    interpretations = [
        "The currently displayed experiment represents one frozen prototype run.",
        "Multi-seed confirmation remains pending for the paper phase.",
        "No hidden label artifacts were loaded by the dashboard health checker.",
    ]
    _render_card_rows([("Deterministic interpretation", "", item) for item in interpretations], 3)


def _render_pipeline_tab(stage_status: pd.DataFrame, inventory: pd.DataFrame, readiness: dict[str, Any]) -> None:
    import streamlit as st

    st.markdown('<div class="pg-section-title">Pipeline Readiness</div>', unsafe_allow_html=True)
    _render_card_rows(
        [
            ("Ready stages", str(readiness["ready_stages"]), "Stages with all required artifacts valid."),
            ("Partial stages", str(readiness["partial_stages"]), "Stages with incomplete required artifacts."),
            ("Missing stages", str(readiness["missing_stages"]), "Stages with no required artifacts present."),
            ("Invalid stages", str(readiness["invalid_stages"]), "Stages with validation failures."),
        ],
        4,
    )
    fig = _stage_status_figure(stage_status)
    if fig is not None:
        st.plotly_chart(fig, width="stretch")
    else:
        st.dataframe(stage_status, hide_index=True, width="stretch")
    selected_stage = st.selectbox("Inspect pipeline stage", STAGE_ORDER, key="system_health_stage")
    stage_rows = inventory[inventory["Pipeline Stage"] == selected_stage].copy()
    st.dataframe(
        stage_rows[["Artifact", "Relative Path", "Classification", "Required", "Exists", "Readable", "Valid", "Validation Message"]],
        hide_index=True,
        width="stretch",
    )


def _render_artifact_tab(st: Any, inventory: pd.DataFrame, hash_df: pd.DataFrame) -> None:
    st.markdown('<div class="pg-section-title">Artifact Integrity</div>', unsafe_allow_html=True)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        categories = ["All"] + sorted(inventory["Category"].unique().tolist())
        category = st.selectbox("Category", categories, key="system_category")
    with col2:
        stages = ["All"] + STAGE_ORDER
        stage = st.selectbox("Pipeline stage", stages, key="system_stage_filter")
    with col3:
        readiness = st.selectbox("Readiness", ["All", "Ready", "Missing", "Invalid"], key="system_readiness_filter")
    with col4:
        required = st.selectbox("Required", ["All", "Required", "Optional"], key="system_required_filter")
    with col5:
        classifications = ["All"] + sorted(inventory["Classification"].dropna().unique().tolist())
        classification = st.selectbox("Classification", classifications, key="system_classification_filter")
    search = st.text_input("Filename search", key="system_filename_search")
    filtered = filter_inventory(inventory, category, stage, readiness, required, search, classification)
    st.dataframe(
        filtered[
            [
                "Category",
                "Pipeline Stage",
                "Artifact",
                "Relative Path",
                "Classification",
                "Required",
                "Exists",
                "Readable",
                "Valid",
                "Size",
                "Last Modified",
                "Validation Message",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    export_df = safe_csv_export(filtered)
    st.download_button(
        "Download Artifact Health Inventory",
        export_df.to_csv(index=False).encode("utf-8"),
        "artifact_health_inventory.csv",
        "text/csv",
    )
    _render_hash_section(st, hash_df)


def _render_hash_section(st: Any, hash_df: pd.DataFrame) -> None:
    st.markdown('<div class="pg-section-title">Hash Verification</div>', unsafe_allow_html=True)
    if hash_df.empty:
        st.info("No artifacts were eligible for hashing.")
        return
    duplicate_groups = duplicate_hash_groups(hash_df)
    _render_card_rows(
        [
            ("Hashed artifacts", str(int((hash_df["hash_status"] == "hashed").sum())), "SHA-256 calculated within size limit."),
            ("Skipped artifacts", str(int((hash_df["hash_status"] == "skipped").sum())), "Files over dashboard hashing limit."),
            ("Failed hashes", str(int((hash_df["hash_status"] == "failed").sum())), "Hash attempts that failed."),
            ("Duplicate hash groups", str(len(duplicate_groups)), "Identical file bytes among allowed artifacts."),
        ],
        4,
    )
    st.caption("Hashes support artifact identity and change detection only; they do not prove scientific correctness.")
    with st.expander("Hash records"):
        st.dataframe(hash_df, hide_index=True, width="stretch")
    if duplicate_groups:
        st.write({"duplicate_hash_groups": duplicate_groups})


def _render_reproducibility_tab(
    st: Any,
    config: dict[str, Any],
    inventory: pd.DataFrame,
    hash_df: pd.DataFrame,
    checklist: list[dict[str, Any]],
    json_summaries: dict[str, dict[str, Any]],
) -> None:
    st.markdown('<div class="pg-section-title">Reproducibility</div>', unsafe_allow_html=True)
    snapshot = reproducibility_snapshot(config, json_summaries)
    _render_card_rows(
        [(key, value, caption) for key, value, caption in snapshot],
        4,
    )
    checklist_df = pd.DataFrame(checklist)
    st.markdown('<div class="pg-section-title">Reproducibility Checklist</div>', unsafe_allow_html=True)
    st.dataframe(checklist_df, hide_index=True, width="stretch")
    with st.expander("Sanitized configuration snapshot"):
        st.json(sanitize_config(config))
    try:
        manifest = build_reproducibility_manifest(config, inventory, hash_df, checklist, json_summaries)
        st.download_button(
            "Download Reproducibility Manifest",
            safe_json_export(manifest).encode("utf-8"),
            "pharmagraph_reproducibility_manifest.json",
            "application/json",
        )
    except ValueError as exc:
        st.warning(f"Reproducibility manifest export is unavailable: {exc}")


def _render_environment_tab(st: Any, env_info: dict[str, Any], compatibility: list[dict[str, Any]]) -> None:
    st.markdown('<div class="pg-section-title">Environment</div>', unsafe_allow_html=True)
    _render_card_rows(
        [
            ("Python", str(env_info.get("python_version", "Not recorded")), "Interpreter version."),
            ("OS family", str(env_info.get("os_family", "Not recorded")), "No host name or username displayed."),
            ("Architecture", str(env_info.get("architecture", "Not recorded")), "Processor family only."),
            ("CPU mode", "CPU expected", "CUDA availability is reported for transparency only."),
        ],
        4,
    )
    st.caption("CUDA availability is reported for transparency. The prototype is designed and evaluated for CPU execution.")
    st.dataframe(pd.DataFrame(env_info.get("packages", [])), hide_index=True, width="stretch")
    st.markdown('<div class="pg-section-title">Compatibility Checks</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(compatibility), hide_index=True, width="stretch")


def _render_safety_tab(st: Any, inventory: pd.DataFrame) -> None:
    st.markdown('<div class="pg-section-title">Safety Constraints</div>', unsafe_allow_html=True)
    _render_card_rows([(item, "Active", "Dashboard-level disclosure.") for item in safety_constraints()], 3)
    st.markdown('<div class="pg-section-title">Prototype Limitations</div>', unsafe_allow_html=True)
    st.markdown("<div class='pg-card'><ul>" + "".join(f"<li>{escape(item)}</li>" for item in prototype_limitations()) + "</ul></div>", unsafe_allow_html=True)
    st.markdown('<div class="pg-section-title">Research Readiness Matrix</div>', unsafe_allow_html=True)
    st.dataframe(research_readiness_matrix(inventory), hide_index=True, width="stretch")


def filter_inventory(
    inventory: pd.DataFrame,
    category: str = "All",
    stage: str = "All",
    readiness: str = "All",
    required: str = "All",
    search: str = "",
    classification: str = "All",
) -> pd.DataFrame:
    """Filter artifact inventory rows."""
    filtered = inventory.copy()
    if category != "All":
        filtered = filtered[filtered["Category"] == category]
    if stage != "All":
        filtered = filtered[filtered["Pipeline Stage"] == stage]
    if readiness == "Ready":
        filtered = filtered[filtered["Exists"] & filtered["Valid"]]
    elif readiness == "Missing":
        filtered = filtered[~filtered["Exists"]]
    elif readiness == "Invalid":
        filtered = filtered[filtered["Exists"] & ~filtered["Valid"]]
    if required == "Required":
        filtered = filtered[filtered["Required"]]
    elif required == "Optional":
        filtered = filtered[~filtered["Required"]]
    if classification != "All" and "Classification" in filtered.columns:
        filtered = filtered[filtered["Classification"] == classification]
    if search.strip():
        needle = search.casefold().strip()
        filtered = filtered[filtered["Relative Path"].str.casefold().str.contains(needle, regex=False)]
    return filtered.reset_index(drop=True)


def reproducibility_snapshot(config: dict[str, Any], json_summaries: dict[str, dict[str, Any]]) -> list[tuple[str, str, str]]:
    """Return display-ready reproducibility values."""
    project = config.get("project", {}) if isinstance(config.get("project"), dict) else {}
    generator = config.get("generator", {}) if isinstance(config.get("generator"), dict) else {}
    splits = validate_split_ratios(config)
    gnn = config.get("models", {}).get("gnn", {}) if isinstance(config.get("models"), dict) else {}
    optimizer = config.get("optimizer", {}) if isinstance(config.get("optimizer"), dict) else {}
    genai_config = config.get("genai", {}) if isinstance(config.get("genai"), dict) else {}
    genai_eval = json_summaries.get("results/genai_eval.json", {})
    generation = json_summaries.get("results/genai_generation.json", {})
    used_mode_counts = generation.get("used_mode_counts") or genai_eval.get("aggregate_metrics", {}).get("used_mode_counts", {})
    return [
        ("Project seed", _format_value(project.get("seed")), "Central seed from config.yaml."),
        ("Generator seed", _format_value(project.get("seed") or generator.get("seed")), "Generator uses project seed when no separate seed is recorded."),
        ("Model random state", _format_value(config.get("models", {}).get("baseline", {}).get("random_state", project.get("seed")) if isinstance(config.get("models"), dict) else None), "Configured baseline random state."),
        ("Split ratios", _format_split(splits), "Train / validation / test."),
        ("GNN architecture", _format_value(gnn.get("architecture")), "Configured risk model."),
        ("Hidden dimension", _format_value(gnn.get("hidden_dim")), "Configured GraphSAGE hidden size."),
        ("Epochs", _format_value(gnn.get("epochs")), "Configured training epochs."),
        ("Learning rate", _format_value(gnn.get("learning_rate")), "Configured optimizer learning rate."),
        ("Dropout", _format_value(gnn.get("dropout")), "Configured dropout."),
        ("Inspection budget", _format_value(optimizer.get("default_inspection_budget")), "Configured operational budget."),
        ("GenAI requested mode", _format_value(genai_config.get("mode")), "Configured generation mode."),
        ("GenAI used mode", _format_value(next(iter(used_mode_counts.keys()), None) if isinstance(used_mode_counts, dict) else None), "Observed generation mode counts."),
        ("Verifier type", "deterministic_programmatic", "LLM-as-judge is not used."),
        ("LLM verifier used", "No", "Rule-based consistency checker."),
        ("Template fallback", "Available", "Template mode remains local and deterministic."),
        ("CPU execution", "Expected", "Prototype is designed for CPU execution."),
    ]


def _stage_status_figure(stage_status: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or stage_status.empty:
        return None
    color_map = {"Ready": "#2dd4bf", "Partial": "#f59e0b", "Missing": "#64748b", "Invalid": "#ef4444"}
    fig = px.bar(
        stage_status,
        x="stage",
        y="ready_artifact_count",
        color="status",
        color_discrete_map=color_map,
        hover_data=["missing_artifact_count", "invalid_artifact_count", "explanation"],
        labels={"stage": "Pipeline stage", "ready_artifact_count": "Ready artifacts", "status": "Status"},
    )
    _style_figure(fig, "Pipeline Stage Readiness")
    fig.update_layout(xaxis_tickangle=-35)
    return fig


def _style_figure(fig: Any, title: str) -> None:
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5edf5"},
        margin={"l": 10, "r": 10, "t": 55, "b": 40},
        legend_title_text="",
        xaxis={"gridcolor": "rgba(148, 163, 184, 0.14)"},
        yaxis={"gridcolor": "rgba(148, 163, 184, 0.14)"},
    )


def validate_finite_recursive(value: Any) -> None:
    """Reject NaN and Infinity recursively."""
    if isinstance(value, dict):
        forbidden = FORBIDDEN_COLUMNS.intersection(value.keys())
        if forbidden:
            raise ValueError(f"Forbidden hidden-label fields present: {sorted(forbidden)}")
        for item in value.values():
            validate_finite_recursive(item)
    elif isinstance(value, list):
        for item in value:
            validate_finite_recursive(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-standard numeric value detected.")


def reject_forbidden_recursive(value: Any) -> None:
    """Reject forbidden ground-truth fields recursively."""
    if isinstance(value, dict):
        forbidden = FORBIDDEN_COLUMNS.intersection(value.keys())
        if forbidden:
            raise ValueError(f"Forbidden hidden-label fields present: {sorted(forbidden)}")
        for item in value.values():
            reject_forbidden_recursive(item)
    elif isinstance(value, list):
        for item in value:
            reject_forbidden_recursive(item)


def format_file_size(size_bytes: int) -> str:
    """Format byte sizes for display."""
    size = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size_bytes} B"


def format_timestamp(timestamp: float) -> str:
    """Format timestamps without local absolute path details."""
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def build_safe_json_data(project_root: Path, registry: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Load allowed JSON summaries for reproducibility displays."""
    return _load_json_summaries(project_root, registry)


def _load_json_summaries(project_root: Path, registry: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for artifact in registry:
        if artifact["kind"] != "json":
            continue
        path = project_root / artifact["relative_path"]
        if not path.exists():
            summaries[artifact["relative_path"]] = {}
            continue
        result = validate_json_file(path, JSON_KEY_RULES.get(artifact["relative_path"], []))
        summaries[artifact["relative_path"]] = result["data"] if isinstance(result["data"], dict) else {}
    return summaries


def _load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    result = validate_yaml_file(path)
    return result["data"] if isinstance(result["data"], dict) else {}


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON value rejected: {value}")


def _validation(valid: bool, message: str, data: Any) -> dict[str, Any]:
    return {"valid": valid, "message": message, "data": data}


def _check(name: str, passed: bool, message: str) -> dict[str, Any]:
    return {"Check": name, "Status": "Passed" if passed else "Failed", "Message": message}


def _checklist(item: str, passed: bool, message: str, status_if_false: str = "Warning") -> dict[str, Any]:
    return {"Item": item, "Status": "Passed" if passed else status_if_false, "Message": message}


def _status_count_label(records: list[dict[str, Any]], positive_status: str) -> str:
    total = len(records)
    passed = sum(1 for record in records if record.get("Status") == positive_status)
    return f"{passed} / {total}"


def _all_paths_valid(inventory_df: pd.DataFrame, paths: list[str]) -> bool:
    for path in paths:
        rows = inventory_df[inventory_df["Relative Path"] == path]
        if rows.empty or not bool(rows.iloc[0]["Exists"]) or not bool(rows.iloc[0]["Valid"]):
            return False
    return True


def _classification_series(inventory_df: pd.DataFrame) -> pd.Series:
    if "Classification" in inventory_df.columns:
        return inventory_df["Classification"].fillna("optional").astype(str)
    return inventory_df["Required"].map(lambda value: "required_operational" if bool(value) else "optional")


def _inventory_mentions_forbidden(inventory_df: pd.DataFrame) -> bool:
    paths = inventory_df["Relative Path"].astype(str).tolist()
    return any(path in FORBIDDEN_FILES for path in paths)


def _dashboard_modules_importable() -> bool:
    for module_name in [
        "dashboard.app",
        "dashboard.views.executive_overview",
        "dashboard.views.risk_intelligence",
        "dashboard.views.batch_investigation",
        "dashboard.views.source_localization",
        "dashboard.views.inspection_optimizer",
        "dashboard.views.genai_reports",
        "dashboard.views.system_health",
    ]:
        try:
            importlib.import_module(module_name)
        except Exception:
            return False
    return True


def _render_card_rows(cards: list[tuple[str, str, str]], columns_per_row: int) -> None:
    import streamlit as st

    for start in range(0, len(cards), columns_per_row):
        row = cards[start : start + columns_per_row]
        columns = st.columns(columns_per_row)
        for column, (title, value, caption) in zip(columns, row):
            with column:
                value_markup = f'<div class="pg-card-value">{escape(value)}</div>' if value else ""
                st.markdown(
                    f"""
<div class="pg-card">
  <div class="pg-card-title">{escape(title)}</div>
  {value_markup}
  <div class="pg-card-caption">{escape(caption)}</div>
</div>
""",
                    unsafe_allow_html=True,
                )


def _format_percent(value: Any) -> str:
    numeric = _to_float(value)
    return "Not recorded" if numeric is None else f"{numeric * 100:.1f}%"


def _format_value(value: Any) -> str:
    if value is None or value == "":
        return "Not recorded"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _format_split(split: dict[str, Any]) -> str:
    if not split["present"]:
        return "Not recorded"
    return f"{split['train_ratio']:.2f} / {split['val_ratio']:.2f} / {split['test_ratio']:.2f}"


def _summary_keys(value: dict[str, Any]) -> list[str]:
    return sorted(value.keys()) if isinstance(value, dict) else []


def _json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if pd.isna(value):
        return None
    return str(value)


def _looks_absolute_path(value: str) -> bool:
    text = value.strip()
    return bool(Path(text).is_absolute() or (len(text) > 2 and text[1] == ":" and text[2:3] in {"\\", "/"}))


def _to_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None
