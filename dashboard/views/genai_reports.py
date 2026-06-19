"""Evidence-grounded GenAI Reports dashboard view."""

from __future__ import annotations

import json
import re
from collections import Counter
from html import escape
from math import isfinite
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import plotly.express as px
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True
except ModuleNotFoundError:
    px = None
    go = None
    PLOTLY_AVAILABLE = False


FORBIDDEN_FIELDS = {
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
MANIFEST_REQUIRED_COLUMNS = {
    "batch_id",
    "requested_mode",
    "used_mode",
    "evidence_item_count",
    "citation_count",
    "report_path",
    "evidence_path",
    "consumer_summary_path",
}
REPORT_SCORE_REQUIRED_COLUMNS = {
    "batch_id",
    "total_claim_count",
    "factual_claim_count",
    "verified_claim_count",
    "contradicted_claim_count",
    "unsupported_claim_count",
    "citation_coverage_rate",
    "factual_consistency_rate",
    "hallucination_rate",
}
CLAIM_REQUIRED_COLUMNS = {"batch_id", "claim_id", "section", "claim_text", "factual", "status"}
VALID_CLAIM_STATUSES = {"verified", "contradicted", "unsupported", "non_factual"}
STATUS_COLORS = {
    "verified": "#2dd4bf",
    "contradicted": "#ef4444",
    "unsupported": "#f59e0b",
    "non_factual": "#64748b",
}
KNOWN_SECTIONS = [
    "Batch Reference",
    "Summary",
    "Timeline",
    "Findings",
    "Probable Source",
    "Recommended Action",
    "Consumer Summary",
]
REPORTS_ROOT = Path("results/reports")
MAX_EVIDENCE_BYTES = 5_000_000


def check_forbidden_columns(df: pd.DataFrame, context: str) -> None:
    """Reject hidden labels and ground-truth fields."""
    forbidden = FORBIDDEN_FIELDS.intersection(df.columns)
    if forbidden:
        raise ValueError(f"{context} contains forbidden columns: {sorted(forbidden)}")


def normalize_bool(value: Any) -> bool:
    """Normalize common boolean-like dashboard values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and isfinite(float(value)):
        return bool(int(value))
    return str(value).strip().lower() in {"true", "1", "yes", "y", "selected"}


def normalize_claim_status(value: Any) -> str:
    """Normalize claim status values."""
    status = str(value).strip().lower().replace("-", "_")
    if status == "non factual":
        status = "non_factual"
    if status not in VALID_CLAIM_STATUSES:
        raise ValueError(f"Invalid claim status: {value}")
    return status


def safe_report_relative_path(path_value: Any) -> str:
    """Validate a project-relative report artifact path."""
    path_text = str(path_value).strip().replace("\\", "/")
    if not path_text:
        raise ValueError("Report artifact path must be non-empty.")
    candidate = Path(path_text)
    if candidate.is_absolute():
        raise ValueError("Report artifact path must be project-relative.")
    if any(part == ".." for part in candidate.parts):
        raise ValueError("Report artifact path traversal is not allowed.")
    normalized = Path(path_text).as_posix()
    if not normalized.startswith("results/reports/"):
        raise ValueError("Report artifact path must stay inside results/reports.")
    return normalized


def resolve_report_path(path_value: Any, project_root: Path) -> Path:
    """Resolve a safe report artifact path under the project root."""
    return project_root / safe_report_relative_path(path_value)


def sanitize_report_filename(value: Any) -> str:
    """Create a safe report download filename fragment."""
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return text.strip("._") or "report"


def validate_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize report manifest rows."""
    check_forbidden_columns(df, "report manifest")
    missing = MANIFEST_REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Report manifest is missing required columns: {sorted(missing)}")
    prepared = df.copy()
    prepared["batch_id"] = prepared["batch_id"].astype(str).str.strip()
    if prepared["batch_id"].eq("").any():
        raise ValueError("Manifest batch_id values must be non-empty.")
    for column in ["evidence_item_count", "citation_count"]:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        if prepared[column].isna().any() or not prepared[column].map(isfinite).all() or (prepared[column] < 0).any():
            raise ValueError(f"{column} values must be finite non-negative numbers.")
    if "gnn_risk_score" in prepared.columns:
        prepared["gnn_risk_score"] = pd.to_numeric(prepared["gnn_risk_score"], errors="coerce")
        if prepared["gnn_risk_score"].isna().any() or not prepared["gnn_risk_score"].map(isfinite).all():
            raise ValueError("gnn_risk_score values must be finite numbers.")
        if not prepared["gnn_risk_score"].between(0, 1).all():
            raise ValueError("gnn_risk_score values must be between 0 and 1.")
    else:
        prepared["gnn_risk_score"] = pd.NA
    for column in ["llm_fallback_used", "structural_fallback_used"]:
        if column not in prepared.columns:
            prepared[column] = False
        prepared[column] = prepared[column].map(normalize_bool)
    for column in ["report_path", "evidence_path", "consumer_summary_path"]:
        prepared[column] = prepared[column].map(safe_report_relative_path)
    prepared["requested_mode"] = prepared["requested_mode"].astype(str)
    prepared["used_mode"] = prepared["used_mode"].astype(str)
    prepared = prepared.sort_values(["gnn_risk_score", "batch_id"], ascending=[False, True], na_position="last")
    return prepared.drop_duplicates("batch_id", keep="first").reset_index(drop=True)


def validate_report_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Validate report-level consistency score rows."""
    check_forbidden_columns(df, "report scores")
    missing = REPORT_SCORE_REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Report score table is missing required columns: {sorted(missing)}")
    prepared = df.copy()
    prepared["batch_id"] = prepared["batch_id"].astype(str).str.strip()
    count_columns = [
        "total_claim_count",
        "factual_claim_count",
        "non_factual_claim_count",
        "verified_claim_count",
        "contradicted_claim_count",
        "unsupported_claim_count",
        "uncited_factual_claim_count",
        "unknown_citation_count",
        "evidence_item_count",
    ]
    for column in count_columns:
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
            if prepared[column].isna().any() or not prepared[column].map(isfinite).all() or (prepared[column] < 0).any():
                raise ValueError(f"{column} values must be finite non-negative numbers.")
    for column in ["citation_coverage_rate", "factual_consistency_rate", "hallucination_rate"]:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
        if prepared[column].isna().any() or not prepared[column].map(isfinite).all() or not prepared[column].between(0, 1).all():
            raise ValueError(f"{column} values must be finite rates in [0, 1].")
    total_factual_checks = prepared["verified_claim_count"] + prepared["contradicted_claim_count"] + prepared["unsupported_claim_count"]
    if (total_factual_checks > prepared["factual_claim_count"]).any():
        raise ValueError("Verified, contradicted and unsupported claims cannot exceed factual claims.")
    for column in ["llm_fallback_used", "structural_fallback_used"]:
        if column in prepared.columns:
            prepared[column] = prepared[column].map(normalize_bool)
    return prepared.sort_values(["batch_id"]).drop_duplicates("batch_id", keep="first").reset_index(drop=True)


def validate_claim_table(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize claim-level audit rows."""
    check_forbidden_columns(df, "claim table")
    missing = CLAIM_REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Claim table is missing required columns: {sorted(missing)}")
    prepared = df.copy()
    prepared["batch_id"] = prepared["batch_id"].astype(str).str.strip()
    prepared["claim_id"] = prepared["claim_id"].astype(str).str.strip()
    if prepared["batch_id"].eq("").any() or prepared["claim_id"].eq("").any():
        raise ValueError("Claim batch_id and claim_id values must be non-empty.")
    prepared["status"] = prepared["status"].map(normalize_claim_status)
    prepared["factual"] = prepared["factual"].map(normalize_bool)
    for column in ["section", "claim_text", "evidence_ids", "cited_evidence_types", "claim_type", "failure_reasons"]:
        if column not in prepared.columns:
            prepared[column] = ""
        prepared[column] = prepared[column].fillna("").astype(str)
    return prepared.sort_values(["batch_id", "claim_id"]).drop_duplicates(["batch_id", "claim_id"], keep="first").reset_index(drop=True)


def validate_evaluation_json(data: dict[str, Any]) -> list[str]:
    """Return missing logical sections from genai_eval.json."""
    required = ["aggregate_metrics", "controlled_corruption_audit"]
    return [key for key in required if key not in data or not isinstance(data.get(key), dict)]


def strip_forbidden_recursive(value: Any) -> Any:
    """Recursively remove forbidden keys from exports and evidence facts."""
    if isinstance(value, dict):
        return {key: strip_forbidden_recursive(item) for key, item in value.items() if key not in FORBIDDEN_FIELDS}
    if isinstance(value, list):
        return [strip_forbidden_recursive(item) for item in value]
    if _is_missing(value):
        return None
    return value


def validate_evidence_pack(evidence_pack: Any) -> list[dict[str, Any]]:
    """Validate and sanitize an evidence pack object."""
    if isinstance(evidence_pack, dict):
        raw_items = evidence_pack.get("evidence_items")
        if raw_items is None:
            raw_items = evidence_pack.get("items")
    elif isinstance(evidence_pack, list):
        raw_items = evidence_pack
    else:
        raise ValueError("Evidence pack must be a JSON object or list.")
    if not isinstance(raw_items, list):
        raise ValueError("Evidence pack must contain a list of evidence items.")
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            raise ValueError("Every evidence item must be an object.")
        evidence_id = str(raw.get("evidence_id") or raw.get("id") or "").strip()
        evidence_type = str(raw.get("evidence_type") or raw.get("type") or "other").strip()
        if not evidence_id:
            raise ValueError("Evidence item is missing evidence_id.")
        if evidence_id in seen:
            raise ValueError(f"Duplicate evidence ID: {evidence_id}")
        seen.add(evidence_id)
        facts = raw.get("facts", {})
        if not isinstance(facts, dict):
            facts = {"value": facts}
        items.append(
            {
                "evidence_id": evidence_id,
                "evidence_type": evidence_type or "other",
                "facts": strip_forbidden_recursive(facts),
                "source": _safe_source_label(raw.get("source", "")),
            }
        )
    return items


def index_evidence_items(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index evidence items by evidence ID."""
    return {str(item["evidence_id"]): item for item in items}


def extract_report_sections(report_text: str) -> dict[str, str]:
    """Extract Markdown h2 sections from a report."""
    sections: dict[str, list[str]] = {"Full Report": []}
    current = "Full Report"
    for line in report_text.splitlines():
        match = re.match(r"^##\s+(.+?)\s*$", line)
        if match:
            current = match.group(1).strip()
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)
    return {section: "\n".join(lines).strip() for section, lines in sections.items() if section == "Full Report" or lines}


def extract_evidence_citations(report_text: str) -> list[str]:
    """Extract unique evidence citations from report text in first-seen order."""
    citations: list[str] = []
    for citation in re.findall(r"\[(E\d+)\]", report_text):
        if citation not in citations:
            citations.append(citation)
    return citations


def find_unknown_citations(citations: list[str], evidence_index: dict[str, dict[str, Any]]) -> list[str]:
    """Return citations not present in the evidence index."""
    return [citation for citation in citations if citation not in evidence_index]


def filter_manifest(
    manifest_df: pd.DataFrame,
    batch_search: str = "",
    requested_modes: list[str] | None = None,
    used_modes: list[str] | None = None,
    llm_fallback_filter: str = "All",
    structural_fallback_filter: str = "All",
    min_evidence_count: int = 0,
    min_citation_count: int = 0,
) -> pd.DataFrame:
    """Apply report-explorer filters to manifest rows."""
    if manifest_df.empty:
        return manifest_df.copy()
    filtered = manifest_df.copy()
    if batch_search.strip():
        filtered = filtered[filtered["batch_id"].str.casefold().str.contains(batch_search.strip().casefold(), regex=False)]
    if requested_modes:
        filtered = filtered[filtered["requested_mode"].isin(requested_modes)]
    if used_modes:
        filtered = filtered[filtered["used_mode"].isin(used_modes)]
    if llm_fallback_filter == "Fallback used":
        filtered = filtered[filtered["llm_fallback_used"]]
    elif llm_fallback_filter == "No fallback":
        filtered = filtered[~filtered["llm_fallback_used"]]
    if structural_fallback_filter == "Fallback used":
        filtered = filtered[filtered["structural_fallback_used"]]
    elif structural_fallback_filter == "No fallback":
        filtered = filtered[~filtered["structural_fallback_used"]]
    filtered = filtered[filtered["evidence_item_count"] >= int(min_evidence_count)]
    filtered = filtered[filtered["citation_count"] >= int(min_citation_count)]
    return filtered.reset_index(drop=True)


def select_default_report(manifest_df: pd.DataFrame) -> str | None:
    """Select the highest-risk manifest batch, falling back to first row."""
    if manifest_df.empty:
        return None
    sorted_df = manifest_df.sort_values(["gnn_risk_score", "batch_id"], ascending=[False, True], na_position="last")
    return str(sorted_df.iloc[0]["batch_id"])


def navigate_report(options: list[str], current: str | None, direction: int) -> str | None:
    """Return previous or next report batch ID."""
    if not options:
        return None
    if current not in options:
        return options[0]
    index = options.index(current)
    return options[(index + direction) % len(options)]


def filter_claims(
    claims_df: pd.DataFrame,
    batch_id: str = "All",
    section: str = "All",
    statuses: list[str] | None = None,
    claim_type: str = "All",
    factual_filter: str = "All",
    evidence_type: str = "All",
    cited_filter: str = "All",
    search_text: str = "",
    failed_only: bool = False,
) -> pd.DataFrame:
    """Apply claim-audit filters."""
    if claims_df.empty:
        return claims_df.copy()
    filtered = claims_df.copy()
    if batch_id != "All":
        filtered = filtered[filtered["batch_id"] == batch_id]
    if section != "All":
        filtered = filtered[filtered["section"] == section]
    if statuses:
        normalized = [normalize_claim_status(status) for status in statuses]
        filtered = filtered[filtered["status"].isin(normalized)]
    if claim_type != "All":
        filtered = filtered[filtered["claim_type"] == claim_type]
    if factual_filter == "Factual":
        filtered = filtered[filtered["factual"]]
    elif factual_filter == "Non-factual":
        filtered = filtered[~filtered["factual"]]
    if evidence_type != "All":
        filtered = filtered[filtered["cited_evidence_types"].str.contains(evidence_type, case=False, regex=False, na=False)]
    if cited_filter == "Cited":
        filtered = filtered[filtered["evidence_ids"].str.strip() != ""]
    elif cited_filter == "Uncited":
        filtered = filtered[filtered["evidence_ids"].str.strip() == ""]
    if search_text.strip():
        filtered = filtered[filtered["claim_text"].str.casefold().str.contains(search_text.strip().casefold(), regex=False)]
    if failed_only:
        filtered = filtered[filtered["status"].isin(["contradicted", "unsupported"])]
    return filtered.reset_index(drop=True)


def calculate_claim_kpis(claims_df: pd.DataFrame) -> dict[str, Any]:
    """Calculate KPI values for a filtered claim set."""
    total = int(len(claims_df))
    cited = int((claims_df["evidence_ids"].fillna("").astype(str).str.strip() != "").sum()) if total and "evidence_ids" in claims_df.columns else 0
    return {
        "claims_shown": total,
        "factual_claims": int(claims_df["factual"].sum()) if total else 0,
        "verified_claims": int((claims_df["status"] == "verified").sum()) if total else 0,
        "contradicted_claims": int((claims_df["status"] == "contradicted").sum()) if total else 0,
        "unsupported_claims": int((claims_df["status"] == "unsupported").sum()) if total else 0,
        "non_factual_claims": int((claims_df["status"] == "non_factual").sum()) if total else 0,
        "citation_coverage": float(cited / total) if total else 0.0,
        "unique_reports": int(claims_df["batch_id"].nunique()) if total else 0,
    }


def calculate_report_kpis(scores_df: pd.DataFrame) -> dict[str, Any]:
    """Calculate aggregate report-level KPIs from report-score rows."""
    if scores_df.empty:
        return {
            "report_count": 0,
            "mean_consistency": None,
            "mean_hallucination": None,
            "mean_citation_coverage": None,
            "total_factual_claims": 0,
        }
    return {
        "report_count": int(len(scores_df)),
        "mean_consistency": float(scores_df["factual_consistency_rate"].mean()),
        "mean_hallucination": float(scores_df["hallucination_rate"].mean()),
        "mean_citation_coverage": float(scores_df["citation_coverage_rate"].mean()),
        "total_factual_claims": int(scores_df["factual_claim_count"].sum()),
    }


def summarize_controlled_audit(audit: dict[str, Any]) -> dict[str, Any]:
    """Summarize controlled-corruption audit results."""
    examples = audit.get("examples", []) if isinstance(audit.get("examples", []), list) else []
    expected_counts = Counter(str(example.get("expected_detection", "")) for example in examples)
    actual_counts = Counter(str(example.get("actual_status", "")) for example in examples)
    return {
        "total_corruptions": int(audit.get("total_corruptions", len(examples)) or 0),
        "detected_corruptions": int(audit.get("detected_corruptions", sum(1 for example in examples if normalize_bool(example.get("detected", False)))) or 0),
        "detection_rate": _to_float(audit.get("detection_rate")),
        "expected_contradicted_cases": int(expected_counts.get("contradicted", 0)),
        "expected_unsupported_cases": int(expected_counts.get("unsupported", 0)),
        "actual_contradicted_cases": int(actual_counts.get("contradicted", 0)),
        "actual_unsupported_cases": int(actual_counts.get("unsupported", 0)),
        "excluded_from_primary_metrics": normalize_bool(audit.get("excluded_from_primary_metrics", False)),
        "examples": examples,
    }


def build_expected_actual_matrix(examples: list[dict[str, Any]]) -> pd.DataFrame:
    """Build expected-versus-actual status counts for corruption examples."""
    if not examples:
        return pd.DataFrame(columns=["expected_detection", "actual_status", "count"])
    rows = [
        {
            "expected_detection": str(example.get("expected_detection", "")),
            "actual_status": str(example.get("actual_status", "")),
        }
        for example in examples
    ]
    return pd.DataFrame(rows).value_counts(["expected_detection", "actual_status"]).reset_index(name="count")


def token_difference(original: str, corrupted: str) -> pd.DataFrame:
    """Build a compact token difference table."""
    original_tokens = original.split()
    corrupted_tokens = corrupted.split()
    length = max(len(original_tokens), len(corrupted_tokens))
    rows = []
    for index in range(length):
        left = original_tokens[index] if index < len(original_tokens) else ""
        right = corrupted_tokens[index] if index < len(corrupted_tokens) else ""
        if left != right:
            rows.append({"position": index + 1, "original": left, "corrupted": right})
    return pd.DataFrame(rows, columns=["position", "original", "corrupted"])


def safe_export_report_scores(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Return report scores safe for CSV export."""
    check_forbidden_columns(scores_df, "report score export")
    return scores_df.drop(columns=list(FORBIDDEN_FIELDS.intersection(scores_df.columns)), errors="ignore").copy()


def safe_export_claims(claims_df: pd.DataFrame) -> pd.DataFrame:
    """Return claim rows safe for CSV export."""
    check_forbidden_columns(claims_df, "claim export")
    return claims_df.drop(columns=list(FORBIDDEN_FIELDS.intersection(claims_df.columns)), errors="ignore").copy()


def safe_export_evidence(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a safe evidence-pack export."""
    return {"evidence_items": strip_forbidden_recursive(items)}


def safe_export_controlled_audit(audit: dict[str, Any]) -> dict[str, Any]:
    """Build a safe controlled-audit export kept separate from real claims."""
    return strip_forbidden_recursive(audit)


def build_report_packet(
    manifest_row: dict[str, Any],
    report_text: str,
    consumer_summary: str,
    evidence_items: list[dict[str, Any]],
    report_score: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build a safe combined report packet."""
    packet = {
        "manifest_metadata": strip_forbidden_recursive(manifest_row),
        "report_text": report_text,
        "consumer_summary": consumer_summary,
        "sanitized_evidence_items": strip_forbidden_recursive(evidence_items),
        "report_level_consistency": strip_forbidden_recursive(report_score or {}),
        "generation_mode": {
            "requested_mode": manifest_row.get("requested_mode"),
            "used_mode": manifest_row.get("used_mode"),
        },
        "research_disclaimer": (
            "Template-mode consistency validates the grounding pipeline; it does not prove that "
            "unrestricted LLM generation is hallucination-free."
        ),
    }
    _reject_forbidden_recursive(packet)
    return packet


def get_file_status(path_value: Any, project_root: Path) -> dict[str, Any]:
    """Return safe report-file availability status."""
    try:
        path = resolve_report_path(path_value, project_root)
    except ValueError as exc:
        return {"status": "Invalid", "message": str(exc), "path": None}
    return {"status": "Ready" if path.exists() else "Missing", "message": "", "path": path}


def read_text_file(path: Path, max_bytes: int = 2_000_000) -> tuple[str, str | None]:
    """Read a local UTF-8 text artifact with safe errors."""
    try:
        if not path.exists():
            return "", "File is missing."
        if path.stat().st_size > max_bytes:
            return "", "File is larger than the dashboard safety limit."
        return path.read_text(encoding="utf-8"), None
    except (OSError, UnicodeDecodeError) as exc:
        return "", f"Could not read file: {exc}"


def read_evidence_file(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Read and sanitize a selected evidence JSON artifact."""
    try:
        if not path.exists():
            return [], "Evidence file is missing."
        if path.stat().st_size > MAX_EVIDENCE_BYTES:
            return [], "Evidence file is larger than the dashboard safety limit."
        data = json.loads(path.read_text(encoding="utf-8"))
        return validate_evidence_pack(data), None
    except json.JSONDecodeError as exc:
        return [], f"Malformed evidence JSON: {exc.msg}"
    except (OSError, ValueError) as exc:
        return [], str(exc)


def evidence_table(items: list[dict[str, Any]], evidence_type: str = "All", evidence_search: str = "", fact_search: str = "") -> pd.DataFrame:
    """Create a compact filtered evidence table."""
    rows = []
    for item in items:
        facts = item.get("facts", {})
        facts_text = json.dumps(facts, sort_keys=True, default=str)
        if evidence_type != "All" and item.get("evidence_type") != evidence_type:
            continue
        if evidence_search.strip() and evidence_search.strip().casefold() not in str(item.get("evidence_id", "")).casefold():
            continue
        if fact_search.strip() and fact_search.strip().casefold() not in facts_text.casefold():
            continue
        rows.append(
            {
                "evidence_id": item.get("evidence_id"),
                "evidence_type": item.get("evidence_type"),
                "source": item.get("source"),
                "facts_preview": _summarize_facts(facts),
            }
        )
    return pd.DataFrame(rows, columns=["evidence_id", "evidence_type", "source", "facts_preview"])


def format_metric(value: Any, display_format: str = "Decimal") -> str:
    """Format rates as decimal or percentage."""
    numeric = _to_float(value)
    if numeric is None:
        return "Not available"
    if display_format == "Percentage":
        return f"{numeric * 100:.2f}%"
    return f"{numeric:.4f}"


def format_null(value: Any) -> str:
    """Format missing values consistently."""
    if _is_missing(value) or str(value) == "<NA>":
        return "Not available"
    return str(value)


def render_genai_reports(data: dict[str, Any]) -> None:
    """Render the GenAI Reports dashboard page."""
    import streamlit as st

    _render_header()
    for error in data.get("errors", []):
        st.warning(f"{error['relative_path']}: {error['error_message']}")

    project_root = Path(data.get("project_root", "."))
    genai = data.get("genai", {})
    evaluation = genai.get("evaluation", {})
    missing_eval = validate_evaluation_json(evaluation)
    if missing_eval:
        st.warning(f"GenAI evaluation summary is missing: {', '.join(missing_eval)}.")

    manifest = _prepare_or_empty(st, genai.get("manifest", pd.DataFrame()), validate_manifest, "Report manifest")
    scores = _prepare_or_empty(st, genai.get("report_scores", pd.DataFrame()), validate_report_scores, "Report scores")
    claims = _prepare_or_empty(st, genai.get("claims", pd.DataFrame()), validate_claim_table, "Claim audit")

    tab1, tab2, tab3, tab4 = st.tabs(["Report Explorer", "Consistency Evaluation", "Claim Audit", "Controlled Corruption Audit"])
    with tab1:
        _render_report_explorer(st, project_root, manifest, scores)
    with tab2:
        _render_consistency_tab(st, evaluation, scores)
    with tab3:
        _render_claim_audit_tab(st, project_root, manifest, claims)
    with tab4:
        _render_corruption_tab(st, evaluation.get("controlled_corruption_audit", {}))


def _render_header() -> None:
    from dashboard.components.layout import render_notice_banner, render_page_header

    render_page_header(
        eyebrow="EVIDENCE-GROUNDED INVESTIGATION REPORTING",
        title="GenAI Reports",
        description=(
            "Explore evidence-cited pharmaceutical investigation reports and deterministic "
            "factual-consistency evaluation results."
        ),
        badges=["Evidence Grounding", "Claim-Level Verification", "Template Baseline", "Hallucination Audit"],
        notice=(
            "The current prototype evaluation uses deterministic template-mode reports grounded in structured evidence packs. "
            "The consistency results verify this grounded reporting pipeline and must not be interpreted as evidence that "
            "unconstrained LLM generation is hallucination-free."
        ),
    )
    render_notice_banner(
        "Controlled corruptions are evaluated separately and are excluded from all primary real-report consistency metrics.",
        variant="info",
    )


def _render_report_explorer(st: Any, project_root: Path, manifest: pd.DataFrame, scores: pd.DataFrame) -> None:
    if manifest.empty:
        st.info("Report manifest is unavailable.")
        return
    filtered = _render_report_filters(st, manifest)
    if filtered.empty:
        st.info("No reports match the current filters.")
        return
    options = filtered["batch_id"].astype(str).tolist()
    current = st.session_state.get("genai_selected_batch")
    if current not in options:
        st.session_state["genai_selected_batch"] = select_default_report(filtered)
    col_prev, col_next, col_select = st.columns([0.8, 0.8, 3])
    with col_prev:
        if st.button("Previous report", key="genai_prev_report"):
            st.session_state["genai_selected_batch"] = navigate_report(options, st.session_state.get("genai_selected_batch"), -1)
    with col_next:
        if st.button("Next report", key="genai_next_report"):
            st.session_state["genai_selected_batch"] = navigate_report(options, st.session_state.get("genai_selected_batch"), 1)
    labels = {
        row["batch_id"]: f"{row['batch_id']} | risk {format_metric(row.get('gnn_risk_score'))} | {row['used_mode']}"
        for _, row in filtered.iterrows()
    }
    with col_select:
        selected_batch = st.selectbox(
            "Report selector",
            options,
            index=options.index(st.session_state["genai_selected_batch"]),
            format_func=lambda value: labels.get(value, value),
            key="genai_report_selector",
        )
    st.session_state["genai_selected_batch"] = selected_batch
    row = filtered[filtered["batch_id"] == selected_batch].iloc[0].to_dict()

    _render_manifest_cards(row)
    _render_file_status(st, row, project_root)

    report_status = get_file_status(row["report_path"], project_root)
    consumer_status = get_file_status(row["consumer_summary_path"], project_root)
    evidence_status = get_file_status(row["evidence_path"], project_root)
    report_text, report_error = read_text_file(report_status["path"]) if report_status["path"] else ("", report_status["message"])
    consumer_text, consumer_error = read_text_file(consumer_status["path"]) if consumer_status["path"] else ("", consumer_status["message"])
    evidence_items, evidence_error = read_evidence_file(evidence_status["path"]) if evidence_status["path"] else ([], evidence_status["message"])
    evidence_index = index_evidence_items(evidence_items)
    citations = extract_evidence_citations(report_text)
    unknown = find_unknown_citations(citations, evidence_index)

    st.markdown('<div class="pg-section-title">Report Content</div>', unsafe_allow_html=True)
    if report_error:
        st.warning(report_error)
    else:
        sections = extract_report_sections(report_text)
        section_options = ["Full Report"] + [section for section in KNOWN_SECTIONS if section in sections] + [
            section for section in sections if section not in {"Full Report", *KNOWN_SECTIONS}
        ]
        selected_section = st.selectbox("Report section", section_options, key="genai_report_section")
        search = st.text_input("Report text search", key="genai_report_search")
        section_text = report_text if selected_section == "Full Report" else sections.get(selected_section, "")
        if search.strip() and search.strip().casefold() not in section_text.casefold():
            st.info("The selected section does not contain the search text.")
        st.markdown(section_text)
    if unknown:
        st.warning(f"Unknown citations in selected report: {', '.join(unknown)}")

    st.markdown('<div class="pg-section-title">Evidence Citation Inspector</div>', unsafe_allow_html=True)
    if citations:
        selected_citation = st.selectbox("Citation", citations, key="genai_citation_selector")
        _render_evidence_item(st, selected_citation, evidence_index.get(selected_citation))
    else:
        st.info("No evidence citations were found in the selected report.")

    st.markdown('<div class="pg-section-title">Evidence Pack Browser</div>', unsafe_allow_html=True)
    if evidence_error:
        st.warning(evidence_error)
    else:
        _render_evidence_browser(st, evidence_items)

    st.markdown('<div class="pg-section-title">Consumer-facing summary</div>', unsafe_allow_html=True)
    st.caption("This summary is informational and is not a medical, legal, or regulatory determination.")
    if consumer_error:
        st.warning(consumer_error)
    else:
        st.text(consumer_text)

    score_row = scores[scores["batch_id"] == selected_batch].iloc[0].to_dict() if not scores.empty and selected_batch in set(scores["batch_id"]) else {}
    packet = build_report_packet(row, report_text, consumer_text, evidence_items, score_row)
    _render_report_downloads(st, selected_batch, report_text, consumer_text, evidence_items, packet)


def _render_consistency_tab(st: Any, evaluation: dict[str, Any], scores: pd.DataFrame) -> None:
    aggregate = evaluation.get("aggregate_metrics", {}) if isinstance(evaluation.get("aggregate_metrics", {}), dict) else {}
    protocol = evaluation.get("protocol", {}) if isinstance(evaluation.get("protocol", {}), dict) else {}
    st.markdown('<div class="pg-section-title">Evaluation Protocol</div>', unsafe_allow_html=True)
    _render_card_rows(
        [
            ("Reports requested", _format_count(protocol.get("report_count_requested")), "Configured consistency evaluation count."),
            ("Reports evaluated", _format_count(protocol.get("report_count_evaluated", aggregate.get("report_count"))), "Actual evaluated reports."),
            ("Requested modes", _format_mapping(aggregate.get("requested_mode_counts")), "Generation modes requested."),
            ("Used modes", _format_mapping(aggregate.get("used_mode_counts")), "Generation modes used."),
            ("Verifier", "Deterministic programmatic checker", "No LLM judge."),
            ("LLM judge used", "No" if not normalize_bool(protocol.get("llm_judge_used", False)) else "Yes", "Verifier type."),
            ("Total claims", _format_count(aggregate.get("total_claim_count")), "All extracted claims."),
            ("Total factual claims", _format_count(aggregate.get("total_factual_claim_count")), "Consistency denominator."),
            ("LLM fallback count", _format_count(aggregate.get("llm_fallback_count")), "Generation fallback count."),
            ("Structural fallback count", _format_count(aggregate.get("structural_fallback_count")), "Report structural fallback count."),
        ],
        5,
    )
    display_format = st.radio("Metric display format", ["Decimal", "Percentage"], horizontal=True, key="genai_metric_display")
    st.markdown('<div class="pg-section-title">Primary Metrics</div>', unsafe_allow_html=True)
    _render_card_rows(
        [
            ("Macro factual consistency", format_metric(aggregate.get("macro_factual_consistency_rate"), display_format), "Mean per-report consistency."),
            ("Micro factual consistency", format_metric(aggregate.get("micro_factual_consistency_rate"), display_format), "Verified factual claims / all factual claims."),
            ("Macro hallucination rate", format_metric(aggregate.get("macro_hallucination_rate"), display_format), "Mean per-report hallucination."),
            ("Micro hallucination rate", format_metric(aggregate.get("micro_hallucination_rate"), display_format), "Contradicted + unsupported / factual claims."),
            ("Mean citation coverage", format_metric(aggregate.get("mean_citation_coverage_rate"), display_format), "Citation coverage across reports."),
            ("Reports with unknown citations", _format_count(aggregate.get("reports_with_unknown_citations")), "Real report count."),
            ("Reports with uncited factual claims", _format_count(aggregate.get("reports_with_uncited_factual_claims")), "Real report count."),
            ("Minimum report consistency", format_metric(aggregate.get("minimum_report_consistency"), display_format), "Worst report rate."),
            ("Maximum report consistency", format_metric(aggregate.get("maximum_report_consistency"), display_format), "Best report rate."),
        ],
        3,
    )
    with st.expander("Metric definitions"):
        st.markdown(
            """
- `factual_consistency_rate = verified factual claims / all factual claims`
- `hallucination_rate = (contradicted + unsupported factual claims) / all factual claims`
- `citation_coverage_rate = cited claims / all extracted claims`
- Non-factual claims are excluded from the factual-consistency denominator.
- Controlled corruptions are excluded from primary real-report metrics.
- Template-mode reports are deterministic.
"""
        )
    if scores.empty:
        st.warning("Report score table is unavailable.")
        return
    sort_option = st.selectbox(
        "Sort reports by",
        ["batch ID", "consistency ascending", "consistency descending", "factual-claim count", "citation coverage"],
        key="genai_score_sort",
    )
    top_n = st.selectbox("Top-N reports", ["10", "20", "30", "All"], index=2, key="genai_score_top_n")
    display_scores = _sort_report_scores(scores, sort_option)
    if top_n != "All":
        display_scores = display_scores.head(int(top_n))
    col1, col2 = st.columns(2)
    with col1:
        fig = _report_metric_bar(display_scores, "factual_consistency_rate", "Factual Consistency by Report")
        _render_chart_or_table(st, fig, display_scores)
    with col2:
        fig = _report_metric_bar(display_scores, "hallucination_rate", "Hallucination Rate by Report")
        _render_chart_or_table(st, fig, display_scores)
    col1, col2 = st.columns(2)
    with col1:
        fig = _report_metric_bar(display_scores, "citation_coverage_rate", "Citation Coverage by Report")
        _render_chart_or_table(st, fig, display_scores)
    with col2:
        fig = _report_metric_bar(display_scores, "factual_claim_count", "Factual-Claim Count by Report", rate=False)
        _render_chart_or_table(st, fig, display_scores)
    col1, col2, col3 = st.columns(3)
    with col1:
        fig = _histogram(scores, "factual_consistency_rate", "Consistency Distribution")
        _render_chart_or_table(st, fig, scores)
    with col2:
        fig = _histogram(scores, "factual_claim_count", "Factual-Claim Count Distribution")
        _render_chart_or_table(st, fig, scores)
    with col3:
        fig = _claim_coverage_scatter(scores)
        _render_chart_or_table(st, fig, scores)
    st.dataframe(safe_export_report_scores(display_scores), hide_index=True, width="stretch")
    st.download_button(
        "Download Report Consistency Scores",
        data=safe_export_report_scores(display_scores).to_csv(index=False).encode("utf-8"),
        file_name="genai_report_consistency_scores.csv",
        mime="text/csv",
    )
    _render_consistency_interpretation(st, aggregate)


def _render_claim_audit_tab(st: Any, project_root: Path, manifest: pd.DataFrame, claims: pd.DataFrame) -> None:
    if claims.empty:
        st.info("Claim audit table is unavailable.")
        return
    filtered = _render_claim_filters(st, claims)
    kpis = calculate_claim_kpis(filtered)
    st.markdown('<div class="pg-section-title">Claim-Level KPIs</div>', unsafe_allow_html=True)
    _render_card_rows(
        [
            ("Claims shown", str(kpis["claims_shown"]), "Filtered claim rows."),
            ("Factual claims", str(kpis["factual_claims"]), "Included in factual denominator."),
            ("Verified claims", str(kpis["verified_claims"]), "Supported by cited evidence."),
            ("Contradicted claims", str(kpis["contradicted_claims"]), "Conflict with cited evidence."),
            ("Unsupported claims", str(kpis["unsupported_claims"]), "Insufficient valid evidence."),
            ("Non-factual claims", str(kpis["non_factual_claims"]), "Excluded from factual scoring."),
            ("Citation coverage", format_metric(kpis["citation_coverage"], "Percentage"), "Filtered cited claim share."),
            ("Unique reports", str(kpis["unique_reports"]), "Reports represented."),
        ],
        4,
    )
    _render_claim_charts(st, filtered)
    st.markdown('<div class="pg-section-title">Searchable Claim Table</div>', unsafe_allow_html=True)
    if filtered.empty:
        st.info("No claims match the current filters.")
    else:
        st.dataframe(safe_export_claims(filtered), hide_index=True, width="stretch")
    _render_claim_detail(st, project_root, manifest, filtered)
    failed = claims[claims["status"].isin(["contradicted", "unsupported"])]
    st.markdown('<div class="pg-section-title">Failed Real Claims</div>', unsafe_allow_html=True)
    if failed.empty:
        st.info("No failed factual claims were observed in the evaluated real reports.")
    else:
        st.dataframe(safe_export_claims(failed), hide_index=True, width="stretch")
    st.download_button(
        "Download Filtered Claim Audit",
        data=safe_export_claims(filtered).to_csv(index=False).encode("utf-8"),
        file_name="genai_claim_audit_filtered.csv",
        mime="text/csv",
        disabled=filtered.empty,
    )


def _render_corruption_tab(st: Any, audit: dict[str, Any]) -> None:
    st.markdown(
        '<div class="pg-disclaimer">These controlled mutations are synthetic checker tests. They are excluded from primary real-report consistency and hallucination metrics.</div>',
        unsafe_allow_html=True,
    )
    if not audit:
        st.info("Controlled corruption audit is unavailable.")
        return
    summary = summarize_controlled_audit(audit)
    examples = summary["examples"]
    st.markdown('<div class="pg-section-title">Audit KPIs</div>', unsafe_allow_html=True)
    _render_card_rows(
        [
            ("Total corruptions", str(summary["total_corruptions"]), "Controlled examples only."),
            ("Detected corruptions", str(summary["detected_corruptions"]), "Detected by deterministic checker."),
            ("Detection rate", format_metric(summary["detection_rate"], "Percentage"), "Controlled-audit sensitivity."),
            ("Expected contradicted", str(summary["expected_contradicted_cases"]), "Expected status count."),
            ("Expected unsupported", str(summary["expected_unsupported_cases"]), "Expected status count."),
            ("Actual contradicted", str(summary["actual_contradicted_cases"]), "Actual checker status."),
            ("Actual unsupported", str(summary["actual_unsupported_cases"]), "Actual checker status."),
            ("Excluded from primary metrics", "Yes" if summary["excluded_from_primary_metrics"] else "No", "Must remain separate."),
        ],
        4,
    )
    if examples:
        examples_df = pd.DataFrame(examples)
        col1, col2 = st.columns(2)
        with col1:
            fig = _detected_figure(examples_df)
            _render_chart_or_table(st, fig, examples_df)
        with col2:
            matrix = build_expected_actual_matrix(examples)
            fig = _expected_actual_figure(matrix)
            _render_chart_or_table(st, fig, matrix)
        st.dataframe(examples_df, hide_index=True, width="stretch")
        labels = [f"{row.get('corruption_type', 'example')} | {row.get('actual_status', '')}" for row in examples]
        selected_label = st.selectbox("Corruption example", labels, key="genai_corruption_example")
        selected = examples[labels.index(selected_label)]
        _render_corruption_example(st, selected)
    _render_corruption_interpretation(st, summary)
    st.download_button(
        "Download Controlled Corruption Audit",
        data=json.dumps(safe_export_controlled_audit(audit), indent=2, sort_keys=True, default=str).encode("utf-8"),
        file_name="genai_controlled_corruption_audit.json",
        mime="application/json",
    )


def _render_report_filters(st: Any, manifest: pd.DataFrame) -> pd.DataFrame:
    st.markdown('<div class="pg-section-title">Report Selection Controls</div>', unsafe_allow_html=True)
    st.session_state.setdefault("genai_requested_modes", sorted(manifest["requested_mode"].unique().tolist()))
    st.session_state.setdefault("genai_used_modes", sorted(manifest["used_mode"].unique().tolist()))
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        batch_search = st.text_input("Batch ID search", key="genai_batch_search")
    with col2:
        requested_modes = st.multiselect("Requested mode", sorted(manifest["requested_mode"].unique()), key="genai_requested_modes")
    with col3:
        used_modes = st.multiselect("Used mode", sorted(manifest["used_mode"].unique()), key="genai_used_modes")
    with col4:
        llm_filter = st.selectbox("LLM fallback", ["All", "Fallback used", "No fallback"], key="genai_llm_fallback")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        structural_filter = st.selectbox("Structural fallback", ["All", "Fallback used", "No fallback"], key="genai_structural_fallback")
    with col2:
        min_evidence = st.number_input("Minimum evidence items", min_value=0, value=0, step=1, key="genai_min_evidence")
    with col3:
        min_citations = st.number_input("Minimum citations", min_value=0, value=0, step=1, key="genai_min_citations")
    with col4:
        st.write("")
        if st.button("Reset report controls", key="genai_reset_report_controls"):
            for key in ["genai_batch_search", "genai_llm_fallback", "genai_structural_fallback", "genai_min_evidence", "genai_min_citations"]:
                st.session_state.pop(key, None)
            st.session_state["genai_requested_modes"] = sorted(manifest["requested_mode"].unique().tolist())
            st.session_state["genai_used_modes"] = sorted(manifest["used_mode"].unique().tolist())
            st.rerun()
    return filter_manifest(manifest, batch_search, requested_modes, used_modes, llm_filter, structural_filter, int(min_evidence), int(min_citations))


def _render_manifest_cards(row: dict[str, Any]) -> None:
    cards = [
        ("Batch ID", format_null(row.get("batch_id")), "Selected report."),
        ("GraphSAGE risk score", format_metric(row.get("gnn_risk_score")), "Operational model score."),
        ("Requested mode", format_null(row.get("requested_mode")), "Configured generation mode."),
        ("Used mode", format_null(row.get("used_mode")), "Actual generation mode."),
        ("Evidence item count", _format_count(row.get("evidence_item_count")), "Structured evidence items."),
        ("Citation count", _format_count(row.get("citation_count")), "Report evidence citations."),
        ("LLM fallback used", _yes_no(row.get("llm_fallback_used")), "Provider fallback status."),
        ("Structural fallback used", _yes_no(row.get("structural_fallback_used")), "Report structure fallback status."),
    ]
    _render_card_rows(cards, 4)


def _render_file_status(st: Any, row: dict[str, Any], project_root: Path) -> None:
    status_cards = []
    for label, column in [("Investigation report", "report_path"), ("Consumer summary", "consumer_summary_path"), ("Evidence pack", "evidence_path")]:
        status = get_file_status(row.get(column), project_root)
        status_cards.append((label, status["status"], status["message"] or "Local report artifact."))
    _render_card_rows(status_cards, 3)


def _render_evidence_item(st: Any, evidence_id: str, item: dict[str, Any] | None) -> None:
    if item is None:
        st.warning(f"Unknown evidence ID: {evidence_id}")
        return
    _render_card_rows(
        [
            ("Evidence ID", str(item.get("evidence_id")), "Selected citation."),
            ("Evidence type", str(item.get("evidence_type")), "Structured evidence category."),
            ("Source category", str(item.get("source", "Not available")), "Sanitized source label."),
        ],
        3,
    )
    st.json(strip_forbidden_recursive(item.get("facts", {})))
    with st.expander("Safe raw evidence JSON"):
        st.json(strip_forbidden_recursive(item))


def _render_evidence_browser(st: Any, items: list[dict[str, Any]]) -> None:
    if not items:
        st.info("No evidence items are available.")
        return
    types = ["All"] + sorted({str(item.get("evidence_type", "other")) for item in items})
    col1, col2, col3 = st.columns(3)
    with col1:
        evidence_type = st.selectbox("Evidence type", types, key="genai_evidence_type")
    with col2:
        evidence_search = st.text_input("Evidence ID search", key="genai_evidence_search")
    with col3:
        fact_search = st.text_input("Fact-key or fact-value search", key="genai_fact_search")
    table = evidence_table(items, evidence_type, evidence_search, fact_search)
    if table.empty:
        st.info("No evidence items match the current filters.")
        return
    st.dataframe(table, hide_index=True, width="stretch")
    selected_id = st.selectbox("Evidence detail", table["evidence_id"].tolist(), key="genai_evidence_detail")
    _render_evidence_item(st, selected_id, index_evidence_items(items).get(selected_id))


def _render_report_downloads(st: Any, batch_id: str, report_text: str, consumer_text: str, evidence_items: list[dict[str, Any]], packet: dict[str, Any]) -> None:
    safe_batch = sanitize_report_filename(batch_id)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.download_button("Download investigation Markdown", report_text.encode("utf-8"), f"{safe_batch}_investigation.md", "text/markdown", disabled=not bool(report_text))
    with col2:
        st.download_button("Download consumer summary TXT", consumer_text.encode("utf-8"), f"{safe_batch}_consumer.txt", "text/plain", disabled=not bool(consumer_text))
    with col3:
        st.download_button(
            "Download evidence pack JSON",
            json.dumps(safe_export_evidence(evidence_items), indent=2, sort_keys=True, default=str).encode("utf-8"),
            f"{safe_batch}_evidence.json",
            "application/json",
            disabled=not bool(evidence_items),
        )
    with col4:
        st.download_button(
            "Download combined report packet",
            json.dumps(packet, indent=2, sort_keys=True, default=str).encode("utf-8"),
            f"genai_report_packet_{safe_batch}.json",
            "application/json",
        )


def _render_claim_filters(st: Any, claims: pd.DataFrame) -> pd.DataFrame:
    st.markdown('<div class="pg-section-title">Claim Filters</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    batch_options = ["All"] + sorted(claims["batch_id"].unique())
    section_options = ["All"] + sorted(claims["section"].unique())
    claim_type_options = ["All"] + sorted(claims["claim_type"].unique())
    with col1:
        batch_id = st.selectbox("Batch ID", batch_options, key="genai_claim_batch")
    with col2:
        section = st.selectbox("Section", section_options, key="genai_claim_section")
    with col3:
        statuses = st.multiselect("Claim status", sorted(VALID_CLAIM_STATUSES), default=sorted(VALID_CLAIM_STATUSES), key="genai_claim_status")
    with col4:
        claim_type = st.selectbox("Claim type", claim_type_options, key="genai_claim_type")
    evidence_types = sorted({part.strip() for value in claims["cited_evidence_types"] for part in str(value).split(";") if part.strip()})
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        factual_filter = st.selectbox("Factual flag", ["All", "Factual", "Non-factual"], key="genai_claim_factual")
    with col2:
        evidence_type = st.selectbox("Evidence type", ["All"] + evidence_types, key="genai_claim_evidence_type")
    with col3:
        cited_filter = st.selectbox("Citation status", ["All", "Cited", "Uncited"], key="genai_claim_cited")
    with col4:
        failed_only = st.checkbox("Only failed claims", key="genai_failed_only")
    search_text = st.text_input("Free-text claim search", key="genai_claim_search")
    if st.button("Reset claim filters", key="genai_reset_claim_filters"):
        for key in [
            "genai_claim_batch",
            "genai_claim_section",
            "genai_claim_status",
            "genai_claim_type",
            "genai_claim_factual",
            "genai_claim_evidence_type",
            "genai_claim_cited",
            "genai_failed_only",
            "genai_claim_search",
        ]:
            st.session_state.pop(key, None)
        st.rerun()
    return filter_claims(claims, batch_id, section, statuses, claim_type, factual_filter, evidence_type, cited_filter, search_text, failed_only)


def _render_claim_charts(st: Any, claims: pd.DataFrame) -> None:
    col1, col2 = st.columns(2)
    with col1:
        fig = _count_bar(claims, "status", "Claim Status Composition", STATUS_COLORS)
        _render_chart_or_table(st, fig, claims)
    with col2:
        factual_df = claims.copy()
        if not factual_df.empty:
            factual_df["factual_label"] = factual_df["factual"].map(lambda value: "Factual" if value else "Non-factual")
        fig = _count_bar(factual_df, "factual_label", "Factual Versus Non-Factual")
        _render_chart_or_table(st, fig, factual_df)
    col1, col2 = st.columns(2)
    with col1:
        fig = _count_bar(claims, "section", "Claims by Section")
        _render_chart_or_table(st, fig, claims)
    with col2:
        type_rows = []
        for value in claims["cited_evidence_types"] if not claims.empty else []:
            for part in str(value).split(";"):
                if part.strip():
                    type_rows.append({"evidence_type": part.strip()})
        type_df = pd.DataFrame(type_rows)
        fig = _count_bar(type_df, "evidence_type", "Claims by Evidence Type")
        _render_chart_or_table(st, fig, type_df)


def _render_claim_detail(st: Any, project_root: Path, manifest: pd.DataFrame, claims: pd.DataFrame) -> None:
    st.markdown('<div class="pg-section-title">Claim Detail Inspector</div>', unsafe_allow_html=True)
    if claims.empty:
        st.info("No claim is available for detail inspection.")
        return
    labels = [f"{row.batch_id} / {row.claim_id} / {row.status}" for row in claims.itertuples()]
    selected = st.selectbox("Claim detail", labels, key="genai_claim_detail")
    row = claims.iloc[labels.index(selected)].to_dict()
    status_text = {
        "verified": "Supported by cited evidence.",
        "contradicted": "Claim contains one or more values that conflict with cited evidence.",
        "unsupported": "Claim lacks sufficient valid cited evidence.",
        "non_factual": "Excluded from factual-consistency scoring.",
    }.get(row["status"], "Status unavailable.")
    _render_card_rows(
        [
            ("Status", row["status"], status_text),
            ("Factual", _yes_no(row["factual"]), "Factual scoring flag."),
            ("Section", row["section"], "Report section."),
            ("Evidence IDs", row.get("evidence_ids", ""), "Cited evidence IDs."),
        ],
        4,
    )
    st.markdown("**Claim text**")
    st.write(row["claim_text"])
    if row.get("failure_reasons"):
        st.warning(row["failure_reasons"])
    evidence_ids = [part.strip() for part in str(row.get("evidence_ids", "")).replace(",", ";").split(";") if part.strip()]
    manifest_row = manifest[manifest["batch_id"] == row["batch_id"]]
    if not manifest_row.empty and evidence_ids:
        status = get_file_status(manifest_row.iloc[0]["evidence_path"], project_root)
        items, error = read_evidence_file(status["path"]) if status["path"] else ([], status["message"])
        if error:
            st.warning(error)
        else:
            index = index_evidence_items(items)
            for evidence_id in evidence_ids:
                _render_evidence_item(st, evidence_id, index.get(evidence_id))


def _render_corruption_example(st: Any, example: dict[str, Any]) -> None:
    _render_card_rows(
        [
            ("Corruption type", str(example.get("corruption_type", "")), "Synthetic checker test."),
            ("Expected detection", str(example.get("expected_detection", "")), "Expected checker status."),
            ("Actual status", str(example.get("actual_status", "")), "Observed checker status."),
            ("Detected", _yes_no(example.get("detected")), str(example.get("failure_reason", ""))),
        ],
        4,
    )
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original claim**")
        st.write(str(example.get("original_claim", "")))
    with col2:
        st.markdown("**Corrupted claim**")
        st.write(str(example.get("corrupted_claim", "")))
    diff = token_difference(str(example.get("original_claim", "")), str(example.get("corrupted_claim", "")))
    if not diff.empty:
        st.dataframe(diff, hide_index=True, width="stretch")


def _render_consistency_interpretation(st: Any, aggregate: dict[str, Any]) -> None:
    insights = []
    if _to_float(aggregate.get("micro_factual_consistency_rate")) == 1.0:
        insights.append("All evaluated template-mode factual claims were supported by their cited evidence packs.")
    if int(_to_float(aggregate.get("reports_with_unknown_citations")) or 0) == 0:
        insights.append("No unknown citations were observed in the evaluated real reports.")
    insights.append("The controlled-corruption audit is separate from the real-report metrics.")
    insights.append("These results validate the deterministic template baseline, not unconstrained LLM generation.")
    _render_card_rows([("Artifact-derived interpretation", "", insight) for insight in insights], 2)


def _render_corruption_interpretation(st: Any, summary: dict[str, Any]) -> None:
    insights = []
    if summary["total_corruptions"] and summary["detected_corruptions"] == summary["total_corruptions"]:
        insights.append(f"The checker detected all {summary['total_corruptions']} configured controlled corruptions.")
    if summary["actual_contradicted_cases"]:
        insights.append("Value substitutions were classified as contradicted.")
    if summary["actual_unsupported_cases"]:
        insights.append("Unknown citations and uncited factual statements were classified as unsupported.")
    insights.append("This audit demonstrates checker sensitivity to the tested corruption patterns only.")
    _render_card_rows([("Controlled-audit interpretation", "", insight) for insight in insights], 2)


def _report_metric_bar(scores: pd.DataFrame, column: str, title: str, rate: bool = True) -> Any:
    if not PLOTLY_AVAILABLE or scores.empty or column not in scores.columns:
        return None
    fig = px.bar(scores, x="batch_id", y=column, hover_data={column: ":.4f"}, labels={"batch_id": "Batch ID", column: column.replace("_", " ").title()})
    fig.update_traces(marker_color="#2dd4bf")
    if rate:
        fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, title)
    return fig


def _histogram(df: pd.DataFrame, column: str, title: str) -> Any:
    if not PLOTLY_AVAILABLE or df.empty or column not in df.columns:
        return None
    fig = px.histogram(df, x=column, nbins=20, labels={column: column.replace("_", " ").title()})
    fig.update_traces(marker_color="#2dd4bf")
    _style_figure(fig, title)
    return fig


def _claim_coverage_scatter(scores: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or scores.empty:
        return None
    size = "evidence_item_count" if "evidence_item_count" in scores.columns else None
    fig = px.scatter(
        scores,
        x="factual_claim_count",
        y="citation_coverage_rate",
        size=size,
        hover_data=["batch_id", "factual_consistency_rate"],
        labels={"factual_claim_count": "Factual claims", "citation_coverage_rate": "Citation coverage"},
    )
    fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, "Factual Claims Versus Citation Coverage")
    return fig


def _count_bar(df: pd.DataFrame, column: str, title: str, colors: dict[str, str] | None = None) -> Any:
    if not PLOTLY_AVAILABLE or df.empty or column not in df.columns:
        return None
    counts = df[column].astype(str).value_counts().reset_index()
    counts.columns = [column, "count"]
    fig = px.bar(counts, x=column, y="count", color=column if colors else None, color_discrete_map=colors, labels={column: "", "count": "Claims"})
    if not colors:
        fig.update_traces(marker_color="#2dd4bf")
    _style_figure(fig, title)
    return fig


def _detected_figure(examples_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or examples_df.empty:
        return None
    examples_df = examples_df.copy()
    examples_df["detected_label"] = examples_df["detected"].map(lambda value: "Detected" if normalize_bool(value) else "Not detected")
    return _count_bar(examples_df, "detected_label", "Detected Versus Not Detected", {"Detected": "#2dd4bf", "Not detected": "#ef4444"})


def _expected_actual_figure(matrix: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or matrix.empty:
        return None
    pivot = matrix.pivot_table(index="expected_detection", columns="actual_status", values="count", fill_value=0)
    fig = go.Figure(data=[go.Heatmap(z=pivot.values, x=pivot.columns, y=pivot.index, colorscale=[[0, "#0f172a"], [1, "#2dd4bf"]])])
    _style_figure(fig, "Expected Versus Actual Status")
    return fig


def _sort_report_scores(scores: pd.DataFrame, sort_option: str) -> pd.DataFrame:
    if sort_option == "consistency ascending":
        return scores.sort_values(["factual_consistency_rate", "batch_id"], ascending=[True, True])
    if sort_option == "consistency descending":
        return scores.sort_values(["factual_consistency_rate", "batch_id"], ascending=[False, True])
    if sort_option == "factual-claim count":
        return scores.sort_values(["factual_claim_count", "batch_id"], ascending=[False, True])
    if sort_option == "citation coverage":
        return scores.sort_values(["citation_coverage_rate", "batch_id"], ascending=[False, True])
    return scores.sort_values("batch_id")


def _prepare_or_empty(st: Any, value: Any, validator: Any, label: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame) or value.empty:
        return pd.DataFrame()
    try:
        return validator(value)
    except ValueError as exc:
        st.error(f"{label}: {exc}")
        return pd.DataFrame()


def _render_chart_or_table(st: Any, fig: Any, fallback_df: pd.DataFrame) -> None:
    if fig is not None:
        st.plotly_chart(fig, width="stretch")
    elif fallback_df.empty:
        st.info("No rows available for this view.")
    else:
        st.dataframe(fallback_df, hide_index=True, width="stretch")


def _render_card_rows(cards: list[tuple[str, str, str]], columns_per_row: int) -> None:
    import streamlit as st

    for start in range(0, len(cards), columns_per_row):
        row_cards = cards[start : start + columns_per_row]
        columns = st.columns(columns_per_row)
        for column, (title, value, caption) in zip(columns, row_cards):
            with column:
                _render_card(st, title, value, caption)


def _render_card(st: Any, title: str, value: str, caption: str) -> None:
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


def _style_figure(fig: Any, title: str) -> None:
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5edf5"},
        margin={"l": 10, "r": 10, "t": 55, "b": 30},
        legend_title_text="",
        xaxis={"gridcolor": "rgba(148, 163, 184, 0.14)"},
        yaxis={"gridcolor": "rgba(148, 163, 184, 0.14)"},
    )


def _summarize_facts(facts: dict[str, Any]) -> str:
    parts = []
    for index, (key, value) in enumerate(facts.items()):
        if index >= 4:
            break
        parts.append(f"{key}: {value}")
    return "; ".join(parts)


def _format_mapping(value: Any) -> str:
    if not isinstance(value, dict) or not value:
        return "Not available"
    return ", ".join(f"{key}: {item}" for key, item in value.items())


def _format_count(value: Any) -> str:
    numeric = _to_float(value)
    return "Not available" if numeric is None else str(int(round(numeric)))


def _yes_no(value: Any) -> str:
    return "Yes" if normalize_bool(value) else "No"


def _safe_source_label(value: Any) -> str:
    text = str(value).strip().replace("\\", "/")
    if not text:
        return ""
    if Path(text).is_absolute() or ".." in Path(text).parts:
        return Path(text).name
    return text


def _to_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(numeric):
        return None
    return numeric


def _reject_forbidden_recursive(value: Any) -> None:
    if isinstance(value, dict):
        forbidden = FORBIDDEN_FIELDS.intersection(value.keys())
        if forbidden:
            raise ValueError(f"Forbidden field(s) found: {sorted(forbidden)}")
        for item in value.values():
            _reject_forbidden_recursive(item)
    elif isinstance(value, list):
        for item in value:
            _reject_forbidden_recursive(item)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
