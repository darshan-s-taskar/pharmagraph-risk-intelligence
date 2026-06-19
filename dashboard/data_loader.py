"""Safe local artifact loading for the PharmaGraph-Integrity dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_ARTIFACT_NAMES = {
    "attack_manifest.csv",
    "labels_batches.csv",
    "labels_nodes.csv",
    "labels_edges.csv",
}

EXPECTED_ARTIFACTS: tuple[dict[str, Any], ...] = (
    {
        "key": "graph_metadata",
        "display_name": "Graph Metadata",
        "relative_path": "data/graph_metadata.json",
        "category": "Graph",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "inspection_plan",
        "display_name": "Inspection Plan",
        "relative_path": "data/inspection_plan.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "source_suspects",
        "display_name": "Operational Source Suspects",
        "relative_path": "data/source_suspects.csv",
        "category": "Localization",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "baselines",
        "display_name": "Baseline Results",
        "relative_path": "results/baselines.json",
        "category": "Models",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "gnn_sage",
        "display_name": "GraphSAGE Results",
        "relative_path": "results/gnn_sage.json",
        "category": "Models",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "comparison",
        "display_name": "Model Comparison JSON",
        "relative_path": "results/comparison.json",
        "category": "Evaluation",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "comparison_table",
        "display_name": "Model Comparison Table",
        "relative_path": "results/comparison_table.csv",
        "category": "Evaluation",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "localization",
        "display_name": "Localization Summary",
        "relative_path": "results/localization.json",
        "category": "Localization",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "optimization",
        "display_name": "Inspection Optimization Summary",
        "relative_path": "results/optimization.json",
        "category": "Operations",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "interception_curve",
        "display_name": "Interception Curve",
        "relative_path": "results/interception_curve.csv",
        "category": "Operations",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "genai_generation",
        "display_name": "GenAI Generation Summary",
        "relative_path": "results/genai_generation.json",
        "category": "GenAI",
        "required_for_dashboard": False,
        "kind": "json",
    },
    {
        "key": "genai_eval",
        "display_name": "GenAI Consistency Evaluation",
        "relative_path": "results/genai_eval.json",
        "category": "GenAI",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "genai_report_scores",
        "display_name": "GenAI Report Scores",
        "relative_path": "results/genai_report_scores.csv",
        "category": "GenAI",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "report_manifest",
        "display_name": "Report Manifest",
        "relative_path": "results/reports/report_manifest.csv",
        "category": "GenAI",
        "required_for_dashboard": False,
        "kind": "csv",
    },
)

RISK_INTELLIGENCE_ARTIFACT_KEYS = {
    "inspection_plan",
    "comparison_table",
    "comparison",
    "gnn_sage",
    "baselines",
}

BATCH_INVESTIGATION_ARTIFACTS: tuple[dict[str, Any], ...] = (
    {
        "key": "inspection_plan",
        "display_name": "Inspection Plan",
        "relative_path": "data/inspection_plan.csv",
        "category": "Operations",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "batches",
        "display_name": "Batch Metadata",
        "relative_path": "data/batches.csv",
        "category": "Operations",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "events",
        "display_name": "Custody Events",
        "relative_path": "data/events.csv",
        "category": "Operations",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "violations",
        "display_name": "Custody Violations",
        "relative_path": "data/violations.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "source_suspects",
        "display_name": "Operational Source Suspects",
        "relative_path": "data/source_suspects.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "batch_risk_scores",
        "display_name": "Batch Risk Scores",
        "relative_path": "data/batch_risk_scores.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "report_manifest",
        "display_name": "Report Manifest",
        "relative_path": "results/reports/report_manifest.csv",
        "category": "Reports",
        "required_for_dashboard": False,
        "kind": "csv",
    },
)

SOURCE_LOCALIZATION_ARTIFACTS: tuple[dict[str, Any], ...] = (
    {
        "key": "localization",
        "display_name": "Localization Summary",
        "relative_path": "results/localization.json",
        "category": "Localization",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "localization_validation_profiles",
        "display_name": "Localization Validation Profiles",
        "relative_path": "results/localization_validation_profiles.csv",
        "category": "Localization",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "source_suspects",
        "display_name": "Operational Source Suspects",
        "relative_path": "data/source_suspects.csv",
        "category": "Operations",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "inspection_plan",
        "display_name": "Inspection Plan",
        "relative_path": "data/inspection_plan.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "events",
        "display_name": "Custody Events",
        "relative_path": "data/events.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "nodes",
        "display_name": "Node Metadata",
        "relative_path": "data/nodes.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "batches",
        "display_name": "Batch Metadata",
        "relative_path": "data/batches.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
)

INSPECTION_OPTIMIZER_ARTIFACTS: tuple[dict[str, Any], ...] = (
    {
        "key": "optimization",
        "display_name": "Inspection Optimization Summary",
        "relative_path": "results/optimization.json",
        "category": "Operations",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "interception_curve",
        "display_name": "Interception Curve",
        "relative_path": "results/interception_curve.csv",
        "category": "Operations",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "inspection_budget_summary",
        "display_name": "Inspection Budget Summary",
        "relative_path": "results/inspection_budget_summary.csv",
        "category": "Operations",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "inspection_plan",
        "display_name": "Operational Inspection Plan",
        "relative_path": "data/inspection_plan.csv",
        "category": "Operations",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "batches",
        "display_name": "Batch Metadata",
        "relative_path": "data/batches.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "events",
        "display_name": "Custody Events",
        "relative_path": "data/events.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "source_suspects",
        "display_name": "Operational Source Suspects",
        "relative_path": "data/source_suspects.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
)

GENAI_REPORTS_ARTIFACTS: tuple[dict[str, Any], ...] = (
    {
        "key": "genai_generation",
        "display_name": "GenAI Generation Summary",
        "relative_path": "results/genai_generation.json",
        "category": "GenAI",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "genai_eval",
        "display_name": "GenAI Consistency Evaluation",
        "relative_path": "results/genai_eval.json",
        "category": "GenAI",
        "required_for_dashboard": True,
        "kind": "json",
    },
    {
        "key": "genai_report_scores",
        "display_name": "GenAI Report Scores",
        "relative_path": "results/genai_report_scores.csv",
        "category": "GenAI",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "genai_claims",
        "display_name": "GenAI Claim Audit",
        "relative_path": "results/genai_claims.csv",
        "category": "GenAI",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "report_manifest",
        "display_name": "Report Manifest",
        "relative_path": "results/reports/report_manifest.csv",
        "category": "GenAI",
        "required_for_dashboard": True,
        "kind": "csv",
    },
    {
        "key": "inspection_plan",
        "display_name": "Inspection Plan",
        "relative_path": "data/inspection_plan.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "batches",
        "display_name": "Batch Metadata",
        "relative_path": "data/batches.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "events",
        "display_name": "Custody Events",
        "relative_path": "data/events.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "violations",
        "display_name": "Custody Violations",
        "relative_path": "data/violations.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
    {
        "key": "source_suspects",
        "display_name": "Operational Source Suspects",
        "relative_path": "data/source_suspects.csv",
        "category": "Operations",
        "required_for_dashboard": False,
        "kind": "csv",
    },
)

def resolve_project_path(path: str | Path, project_root: Path | None = None) -> Path:
    """Resolve a path relative to the repository root."""
    root = project_root or PROJECT_ROOT
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def artifact_exists(path: str | Path, project_root: Path | None = None) -> bool:
    """Return whether a local artifact exists."""
    _ensure_allowed_path(path)
    return resolve_project_path(path, project_root).exists()


def load_json_artifact(path: str | Path, project_root: Path | None = None) -> dict[str, Any]:
    """Load a JSON artifact with safe missing and malformed handling."""
    _ensure_allowed_path(path)
    resolved = resolve_project_path(path, project_root)
    result: dict[str, Any] = {
        "data": {},
        "exists": resolved.exists(),
        "error_message": None,
        "path": str(resolved),
        "relative_path": _relative_path(path),
    }
    if not resolved.exists():
        return result
    try:
        with resolved.open("r", encoding="utf-8") as handle:
            result["data"] = json.load(handle)
    except json.JSONDecodeError as exc:
        result["data"] = {}
        result["error_message"] = f"Malformed JSON: {exc.msg}"
    except OSError as exc:
        result["data"] = {}
        result["error_message"] = f"Could not read JSON artifact: {exc}"
    return result


def load_csv_artifact(path: str | Path, project_root: Path | None = None) -> dict[str, Any]:
    """Load a CSV artifact with safe missing and malformed handling."""
    _ensure_allowed_path(path)
    resolved = resolve_project_path(path, project_root)
    result: dict[str, Any] = {
        "data": pd.DataFrame(),
        "exists": resolved.exists(),
        "error_message": None,
        "path": str(resolved),
        "relative_path": _relative_path(path),
    }
    if not resolved.exists():
        return result
    try:
        result["data"] = pd.read_csv(resolved, encoding="utf-8")
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        result["data"] = pd.DataFrame()
        result["error_message"] = f"Malformed CSV: {exc}"
    return result


def get_artifact_status(project_root: Path | None = None) -> list[dict[str, Any]]:
    """Return dashboard artifact readiness records."""
    records: list[dict[str, Any]] = []
    for artifact in EXPECTED_ARTIFACTS:
        relative_path = artifact["relative_path"]
        resolved = resolve_project_path(relative_path, project_root)
        records.append(
            {
                "key": artifact["key"],
                "display_name": artifact["display_name"],
                "relative_path": relative_path,
                "exists": resolved.exists(),
                "category": artifact["category"],
                "required_for_dashboard": bool(artifact["required_for_dashboard"]),
                "error_message": None,
            }
        )
    return records


def load_executive_overview_data(project_root: Path | None = None) -> dict[str, Any]:
    """Load frozen artifacts needed by the Executive Overview page."""
    json_artifacts: dict[str, dict[str, Any]] = {}
    csv_artifacts: dict[str, dict[str, Any]] = {}
    for artifact in EXPECTED_ARTIFACTS:
        if artifact["kind"] == "json":
            json_artifacts[artifact["key"]] = load_json_artifact(artifact["relative_path"], project_root)
        else:
            csv_artifacts[artifact["key"]] = load_csv_artifact(artifact["relative_path"], project_root)

    status_records = get_artifact_status(project_root)
    ready_count = sum(1 for record in status_records if record["exists"])
    gnn = json_artifacts.get("gnn_sage", {}).get("data", {})
    comparison = json_artifacts.get("comparison", {}).get("data", {})
    localization = json_artifacts.get("localization", {}).get("data", {})
    optimization = json_artifacts.get("optimization", {}).get("data", {})
    genai_eval = json_artifacts.get("genai_eval", {}).get("data", {})
    genai_generation = json_artifacts.get("genai_generation", {}).get("data", {})

    return {
        "project_root": str(project_root or PROJECT_ROOT),
        "artifacts": status_records,
        "artifact_summary": {
            "ready_count": ready_count,
            "total_count": len(status_records),
            "missing_count": len(status_records) - ready_count,
        },
        "errors": _collect_errors(json_artifacts, csv_artifacts),
        "graph": json_artifacts.get("graph_metadata", {}).get("data", {}),
        "graphsage": {
            "test_metrics": gnn.get("test_metrics", {}),
            "split_counts": gnn.get("split_counts", {}),
            "positive_counts": gnn.get("positive_counts", {}),
        },
        "baselines": json_artifacts.get("baselines", {}).get("data", {}),
        "comparison": {
            "summary": comparison,
            "table": csv_artifacts.get("comparison_table", {}).get("data", pd.DataFrame()),
        },
        "localization": {
            "summary": localization,
            "per_batch": pd.DataFrame(),
            "test_metrics": localization.get("test_metrics", {}),
            "random_expected_baseline": localization.get("random_expected_baseline", {}),
        },
        "optimization": {
            "summary": optimization,
            "interception_curve": csv_artifacts.get("interception_curve", {}).get("data", pd.DataFrame()),
            "strategies": optimization.get("strategies", {}),
            "graphsage_improvement": optimization.get("graphsage_improvement", {}),
        },
        "genai": {
            "generation": genai_generation,
            "eval": genai_eval,
            "report_scores": csv_artifacts.get("genai_report_scores", {}).get("data", pd.DataFrame()),
            "report_manifest": csv_artifacts.get("report_manifest", {}).get("data", pd.DataFrame()),
            "aggregate_metrics": genai_eval.get("aggregate_metrics", {}),
        },
        "operations": {
            "inspection_plan": csv_artifacts.get("inspection_plan", {}).get("data", pd.DataFrame()),
            "source_suspects": csv_artifacts.get("source_suspects", {}).get("data", pd.DataFrame()),
        },
    }


def load_executive_overview_data_cached(project_root: Path | None = None) -> dict[str, Any]:
    """Thin Streamlit-cached wrapper around executive overview loading."""
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def _cached(root_text: str) -> dict[str, Any]:
        return load_executive_overview_data(Path(root_text))

    return _cached(str(project_root or PROJECT_ROOT))


def load_risk_intelligence_data(project_root: Path | None = None) -> dict[str, Any]:
    """Load only the frozen artifacts allowed for Risk Intelligence."""
    selected_artifacts = [artifact for artifact in EXPECTED_ARTIFACTS if artifact["key"] in RISK_INTELLIGENCE_ARTIFACT_KEYS]
    json_artifacts: dict[str, dict[str, Any]] = {}
    csv_artifacts: dict[str, dict[str, Any]] = {}
    for artifact in selected_artifacts:
        if artifact["kind"] == "json":
            json_artifacts[artifact["key"]] = load_json_artifact(artifact["relative_path"], project_root)
        else:
            csv_artifacts[artifact["key"]] = load_csv_artifact(artifact["relative_path"], project_root)

    status_records: list[dict[str, Any]] = []
    for artifact in selected_artifacts:
        resolved = resolve_project_path(artifact["relative_path"], project_root)
        status_records.append(
            {
                "key": artifact["key"],
                "display_name": artifact["display_name"],
                "relative_path": artifact["relative_path"],
                "exists": resolved.exists(),
                "category": artifact["category"],
                "required_for_dashboard": bool(artifact["required_for_dashboard"]),
                "error_message": None,
            }
        )

    ready_count = sum(1 for record in status_records if record["exists"])
    return {
        "project_root": str(project_root or PROJECT_ROOT),
        "artifacts": status_records,
        "artifact_summary": {
            "ready_count": ready_count,
            "total_count": len(status_records),
            "missing_count": len(status_records) - ready_count,
        },
        "errors": _collect_errors(json_artifacts, csv_artifacts),
        "operations": {
            "inspection_plan": csv_artifacts.get("inspection_plan", {}).get("data", pd.DataFrame()),
        },
        "comparison": {
            "summary": json_artifacts.get("comparison", {}).get("data", {}),
            "table": csv_artifacts.get("comparison_table", {}).get("data", pd.DataFrame()),
        },
        "graphsage": {
            "summary": json_artifacts.get("gnn_sage", {}).get("data", {}),
        },
        "baselines": json_artifacts.get("baselines", {}).get("data", {}),
    }


def load_risk_intelligence_data_cached(project_root: Path | None = None) -> dict[str, Any]:
    """Thin Streamlit-cached wrapper around Risk Intelligence loading."""
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def _cached(root_text: str) -> dict[str, Any]:
        return load_risk_intelligence_data(Path(root_text))

    return _cached(str(project_root or PROJECT_ROOT))


def load_batch_investigation_data(project_root: Path | None = None) -> dict[str, Any]:
    """Load only operational artifacts allowed for Batch Investigation."""
    csv_artifacts: dict[str, dict[str, Any]] = {}
    for artifact in BATCH_INVESTIGATION_ARTIFACTS:
        csv_artifacts[artifact["key"]] = load_csv_artifact(artifact["relative_path"], project_root)

    status_records: list[dict[str, Any]] = []
    for artifact in BATCH_INVESTIGATION_ARTIFACTS:
        resolved = resolve_project_path(artifact["relative_path"], project_root)
        status_records.append(
            {
                "key": artifact["key"],
                "display_name": artifact["display_name"],
                "relative_path": artifact["relative_path"],
                "exists": resolved.exists(),
                "category": artifact["category"],
                "required_for_dashboard": bool(artifact["required_for_dashboard"]),
                "error_message": None,
            }
        )

    ready_count = sum(1 for record in status_records if record["exists"])
    return {
        "project_root": str(project_root or PROJECT_ROOT),
        "artifacts": status_records,
        "artifact_summary": {
            "ready_count": ready_count,
            "total_count": len(status_records),
            "missing_count": len(status_records) - ready_count,
        },
        "errors": _collect_errors({}, csv_artifacts),
        "operations": {
            "inspection_plan": csv_artifacts.get("inspection_plan", {}).get("data", pd.DataFrame()),
            "batches": csv_artifacts.get("batches", {}).get("data", pd.DataFrame()),
            "events": csv_artifacts.get("events", {}).get("data", pd.DataFrame()),
            "violations": csv_artifacts.get("violations", {}).get("data", pd.DataFrame()),
            "source_suspects": csv_artifacts.get("source_suspects", {}).get("data", pd.DataFrame()),
            "batch_risk_scores": csv_artifacts.get("batch_risk_scores", {}).get("data", pd.DataFrame()),
            "report_manifest": csv_artifacts.get("report_manifest", {}).get("data", pd.DataFrame()),
        },
    }


def load_batch_investigation_data_cached(project_root: Path | None = None) -> dict[str, Any]:
    """Thin Streamlit-cached wrapper around Batch Investigation loading."""
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def _cached(root_text: str) -> dict[str, Any]:
        return load_batch_investigation_data(Path(root_text))

    return _cached(str(project_root or PROJECT_ROOT))


def load_source_localization_data(project_root: Path | None = None) -> dict[str, Any]:
    """Load only artifacts allowed for Source Localization Intelligence."""
    json_artifacts: dict[str, dict[str, Any]] = {}
    csv_artifacts: dict[str, dict[str, Any]] = {}
    for artifact in SOURCE_LOCALIZATION_ARTIFACTS:
        if artifact["kind"] == "json":
            json_artifacts[artifact["key"]] = load_json_artifact(artifact["relative_path"], project_root)
        else:
            csv_artifacts[artifact["key"]] = load_csv_artifact(artifact["relative_path"], project_root)

    status_records: list[dict[str, Any]] = []
    for artifact in SOURCE_LOCALIZATION_ARTIFACTS:
        resolved = resolve_project_path(artifact["relative_path"], project_root)
        status_records.append(
            {
                "key": artifact["key"],
                "display_name": artifact["display_name"],
                "relative_path": artifact["relative_path"],
                "exists": resolved.exists(),
                "category": artifact["category"],
                "required_for_dashboard": bool(artifact["required_for_dashboard"]),
                "error_message": None,
            }
        )

    ready_count = sum(1 for record in status_records if record["exists"])
    return {
        "project_root": str(project_root or PROJECT_ROOT),
        "artifacts": status_records,
        "artifact_summary": {
            "ready_count": ready_count,
            "total_count": len(status_records),
            "missing_count": len(status_records) - ready_count,
        },
        "errors": _collect_errors(json_artifacts, csv_artifacts),
        "localization": json_artifacts.get("localization", {}).get("data", {}),
        "operations": {
            "validation_profiles": csv_artifacts.get("localization_validation_profiles", {}).get("data", pd.DataFrame()),
            "source_suspects": csv_artifacts.get("source_suspects", {}).get("data", pd.DataFrame()),
            "inspection_plan": csv_artifacts.get("inspection_plan", {}).get("data", pd.DataFrame()),
            "events": csv_artifacts.get("events", {}).get("data", pd.DataFrame()),
            "nodes": csv_artifacts.get("nodes", {}).get("data", pd.DataFrame()),
            "batches": csv_artifacts.get("batches", {}).get("data", pd.DataFrame()),
        },
    }


def load_source_localization_data_cached(project_root: Path | None = None) -> dict[str, Any]:
    """Thin Streamlit-cached wrapper around Source Localization loading."""
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def _cached(root_text: str) -> dict[str, Any]:
        return load_source_localization_data(Path(root_text))

    return _cached(str(project_root or PROJECT_ROOT))


def load_inspection_optimizer_data(project_root: Path | None = None) -> dict[str, Any]:
    """Load only artifacts allowed for Inspection Optimizer."""
    json_artifacts: dict[str, dict[str, Any]] = {}
    csv_artifacts: dict[str, dict[str, Any]] = {}
    for artifact in INSPECTION_OPTIMIZER_ARTIFACTS:
        if artifact["kind"] == "json":
            json_artifacts[artifact["key"]] = load_json_artifact(artifact["relative_path"], project_root)
        else:
            csv_artifacts[artifact["key"]] = load_csv_artifact(artifact["relative_path"], project_root)

    status_records: list[dict[str, Any]] = []
    for artifact in INSPECTION_OPTIMIZER_ARTIFACTS:
        resolved = resolve_project_path(artifact["relative_path"], project_root)
        status_records.append(
            {
                "key": artifact["key"],
                "display_name": artifact["display_name"],
                "relative_path": artifact["relative_path"],
                "exists": resolved.exists(),
                "category": artifact["category"],
                "required_for_dashboard": bool(artifact["required_for_dashboard"]),
                "error_message": None,
            }
        )

    ready_count = sum(1 for record in status_records if record["exists"])
    return {
        "project_root": str(project_root or PROJECT_ROOT),
        "artifacts": status_records,
        "artifact_summary": {
            "ready_count": ready_count,
            "total_count": len(status_records),
            "missing_count": len(status_records) - ready_count,
        },
        "errors": _collect_errors(json_artifacts, csv_artifacts),
        "optimization": json_artifacts.get("optimization", {}).get("data", {}),
        "operations": {
            "interception_curve": csv_artifacts.get("interception_curve", {}).get("data", pd.DataFrame()),
            "inspection_budget_summary": csv_artifacts.get("inspection_budget_summary", {}).get("data", pd.DataFrame()),
            "inspection_plan": csv_artifacts.get("inspection_plan", {}).get("data", pd.DataFrame()),
            "batches": csv_artifacts.get("batches", {}).get("data", pd.DataFrame()),
            "events": csv_artifacts.get("events", {}).get("data", pd.DataFrame()),
            "source_suspects": csv_artifacts.get("source_suspects", {}).get("data", pd.DataFrame()),
        },
    }


def load_inspection_optimizer_data_cached(project_root: Path | None = None) -> dict[str, Any]:
    """Thin Streamlit-cached wrapper around Inspection Optimizer loading."""
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def _cached(root_text: str) -> dict[str, Any]:
        return load_inspection_optimizer_data(Path(root_text))

    return _cached(str(project_root or PROJECT_ROOT))


def load_genai_reports_data(project_root: Path | None = None) -> dict[str, Any]:
    """Load only frozen artifacts allowed for GenAI Reports."""
    json_artifacts: dict[str, dict[str, Any]] = {}
    csv_artifacts: dict[str, dict[str, Any]] = {}
    for artifact in GENAI_REPORTS_ARTIFACTS:
        if artifact["kind"] == "json":
            json_artifacts[artifact["key"]] = load_json_artifact(artifact["relative_path"], project_root)
        else:
            csv_artifacts[artifact["key"]] = load_csv_artifact(artifact["relative_path"], project_root)

    status_records: list[dict[str, Any]] = []
    for artifact in GENAI_REPORTS_ARTIFACTS:
        resolved = resolve_project_path(artifact["relative_path"], project_root)
        status_records.append(
            {
                "key": artifact["key"],
                "display_name": artifact["display_name"],
                "relative_path": artifact["relative_path"],
                "exists": resolved.exists(),
                "category": artifact["category"],
                "required_for_dashboard": bool(artifact["required_for_dashboard"]),
                "error_message": None,
            }
        )

    ready_count = sum(1 for record in status_records if record["exists"])
    return {
        "project_root": str(project_root or PROJECT_ROOT),
        "artifacts": status_records,
        "artifact_summary": {
            "ready_count": ready_count,
            "total_count": len(status_records),
            "missing_count": len(status_records) - ready_count,
        },
        "errors": _collect_errors(json_artifacts, csv_artifacts),
        "genai": {
            "generation": json_artifacts.get("genai_generation", {}).get("data", {}),
            "evaluation": json_artifacts.get("genai_eval", {}).get("data", {}),
            "report_scores": csv_artifacts.get("genai_report_scores", {}).get("data", pd.DataFrame()),
            "claims": csv_artifacts.get("genai_claims", {}).get("data", pd.DataFrame()),
            "manifest": csv_artifacts.get("report_manifest", {}).get("data", pd.DataFrame()),
        },
        "operations": {
            "inspection_plan": csv_artifacts.get("inspection_plan", {}).get("data", pd.DataFrame()),
            "batches": csv_artifacts.get("batches", {}).get("data", pd.DataFrame()),
            "events": csv_artifacts.get("events", {}).get("data", pd.DataFrame()),
            "violations": csv_artifacts.get("violations", {}).get("data", pd.DataFrame()),
            "source_suspects": csv_artifacts.get("source_suspects", {}).get("data", pd.DataFrame()),
        },
    }


def load_genai_reports_data_cached(project_root: Path | None = None) -> dict[str, Any]:
    """Thin Streamlit-cached wrapper around GenAI Reports loading."""
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def _cached(root_text: str) -> dict[str, Any]:
        return load_genai_reports_data(Path(root_text))

    return _cached(str(project_root or PROJECT_ROOT))


def _collect_errors(
    json_artifacts: dict[str, dict[str, Any]],
    csv_artifacts: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for collection in (json_artifacts, csv_artifacts):
        for key, result in collection.items():
            if result.get("error_message"):
                errors.append(
                    {
                        "key": key,
                        "relative_path": str(result.get("relative_path", "")),
                        "error_message": str(result["error_message"]),
                    }
                )
    return errors


def _relative_path(path: str | Path) -> str:
    return Path(path).as_posix()


def _ensure_allowed_path(path: str | Path) -> None:
    path_text = Path(path).as_posix()
    if any(forbidden in path_text for forbidden in FORBIDDEN_ARTIFACT_NAMES):
        raise ValueError(f"Forbidden dashboard artifact path: {path_text}")
