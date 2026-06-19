"""Batch Investigation workspace for operational custody evidence."""

from __future__ import annotations

import json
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


REQUIRED_INSPECTION_COLUMNS = {
    "inspection_rank",
    "batch_id",
    "split",
    "gnn_risk_score",
    "gnn_prediction",
    "selected_under_default_budget",
}
REQUIRED_EVENT_COLUMNS = {"batch_id", "event_type", "timestamp", "node_id"}
REQUIRED_SOURCE_COLUMNS = {"batch_id", "rank", "suspect_node_id", "suspect_score"}
FORBIDDEN_COLUMNS = {
    "y_true",
    "batch_authenticity",
    "true_source_node_id",
    "is_true_source",
    "attack_types",
    "inspection_priority",
    "node_risk_label",
    "edge_risk_label",
    "is_counterfeit",
}
RISK_BANDS = ["Critical", "High", "Medium", "Low"]
SPLIT_OPTIONS = ["All", "train", "val", "test"]
INSPECTION_FILTERS = ["All batches", "Selected under default budget", "Model flagged only"]
METADATA_LABELS = {
    "drug_id": "Drug ID",
    "drug_name": "Drug Name",
    "atc_code": "ATC Code",
    "quantity": "Quantity",
    "manufacture_date": "Manufacture Date",
    "manufacturing_date": "Manufacturing Date",
    "expiry_date": "Expiry Date",
    "serial_id": "Serial ID",
    "serialization_id": "Serialization ID",
    "declared_manufacturer": "Declared Manufacturer",
}
SEVERITY_ORDER = {"high": 3, "medium": 2, "low": 1, "unknown": 0}


def assign_risk_band(score: Any) -> str:
    """Assign deterministic risk bands matching Risk Intelligence."""
    numeric = _to_float(score)
    if numeric is None:
        raise ValueError(f"Invalid risk score: {score}")
    if numeric >= 0.90:
        return "Critical"
    if numeric >= 0.70:
        return "High"
    if numeric >= 0.40:
        return "Medium"
    return "Low"


def check_forbidden_columns(df: pd.DataFrame, context: str) -> None:
    """Reject ground-truth-only fields in operational dashboard data."""
    forbidden = FORBIDDEN_COLUMNS.intersection(df.columns)
    if forbidden:
        raise ValueError(f"{context} contains forbidden columns: {sorted(forbidden)}")


def validate_inspection_plan(df: pd.DataFrame) -> None:
    """Validate inspection-plan rows used by the investigation page."""
    check_forbidden_columns(df, "inspection plan")
    missing = REQUIRED_INSPECTION_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Inspection plan is missing required columns: {sorted(missing)}")
    if df["batch_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Inspection plan batch_id values must be non-empty.")
    if df["batch_id"].duplicated().any():
        raise ValueError("Inspection plan batch_id values must be unique.")
    risk_scores = pd.to_numeric(df["gnn_risk_score"], errors="coerce")
    if risk_scores.isna().any() or not risk_scores.map(isfinite).all():
        raise ValueError("gnn_risk_score must be numeric and finite.")
    if not risk_scores.between(0, 1).all():
        raise ValueError("gnn_risk_score values must be between 0 and 1.")
    ranks = pd.to_numeric(df["inspection_rank"], errors="coerce")
    if ranks.isna().any() or not ranks.map(isfinite).all():
        raise ValueError("inspection_rank must be numeric and finite.")


def prepare_inspection_plan(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize inspection-plan values for rendering and filtering."""
    validate_inspection_plan(df)
    prepared = df.copy()
    prepared["batch_id"] = prepared["batch_id"].astype(str)
    prepared["split"] = prepared["split"].astype(str)
    prepared["inspection_rank"] = pd.to_numeric(prepared["inspection_rank"], errors="coerce").astype(int)
    prepared["gnn_risk_score"] = pd.to_numeric(prepared["gnn_risk_score"], errors="coerce")
    prepared["gnn_prediction"] = prepared["gnn_prediction"].map(_to_bool).astype(bool)
    prepared["selected_under_default_budget"] = prepared["selected_under_default_budget"].map(_to_bool).astype(bool)
    prepared["risk_band"] = prepared["gnn_risk_score"].map(assign_risk_band)
    return prepared


def validate_events(df: pd.DataFrame) -> list[str]:
    """Validate event data and return non-fatal warnings."""
    check_forbidden_columns(df, "events")
    if df.empty:
        return []
    missing = REQUIRED_EVENT_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Events are missing required columns: {sorted(missing)}")
    parsed = pd.to_datetime(df["timestamp"], errors="coerce")
    malformed_count = int(parsed.isna().sum())
    return [f"{malformed_count} event timestamp(s) could not be parsed."] if malformed_count else []


def validate_source_suspects(df: pd.DataFrame) -> None:
    """Validate operational source-suspect rows when present."""
    check_forbidden_columns(df, "source suspects")
    if df.empty:
        return
    missing = REQUIRED_SOURCE_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Source suspects are missing required columns: {sorted(missing)}")


def filter_available_batches(
    plan_df: pd.DataFrame,
    search_text: str = "",
    split_filter: str = "All",
    risk_bands: list[str] | None = None,
    inspection_filter: str = "All batches",
) -> pd.DataFrame:
    """Filter batches available in the selector."""
    filtered = plan_df.copy()
    if search_text.strip():
        pattern = search_text.strip().casefold()
        filtered = filtered[filtered["batch_id"].str.casefold().str.contains(pattern, regex=False)]
    if split_filter != "All":
        filtered = filtered[filtered["split"] == split_filter]
    selected_bands = risk_bands or RISK_BANDS
    filtered = filtered[filtered["risk_band"].isin(selected_bands)]
    if inspection_filter == "Selected under default budget":
        filtered = filtered[filtered["selected_under_default_budget"]]
    elif inspection_filter == "Model flagged only":
        filtered = filtered[filtered["gnn_prediction"]]
    return filtered.sort_values(["gnn_risk_score", "inspection_rank", "batch_id"], ascending=[False, True, True]).reset_index(drop=True)


def select_default_batch(filtered_df: pd.DataFrame) -> str | None:
    """Select the highest-risk batch remaining after filtering."""
    if filtered_df.empty:
        return None
    return str(filtered_df.iloc[0]["batch_id"])


def move_batch_selection(batch_ids: list[str], current_batch_id: str | None, direction: str) -> str | None:
    """Move to the previous or next batch in the filtered list."""
    if not batch_ids:
        return None
    if current_batch_id not in batch_ids:
        return batch_ids[0]
    index = batch_ids.index(current_batch_id)
    if direction == "previous":
        return batch_ids[max(0, index - 1)]
    if direction == "next":
        return batch_ids[min(len(batch_ids) - 1, index + 1)]
    raise ValueError("direction must be 'previous' or 'next'.")


def prepare_events_for_batch(events_df: pd.DataFrame, batch_id: str, violations_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Prepare chronological event rows for one batch."""
    if events_df.empty:
        return pd.DataFrame()
    batch_events = events_df[events_df["batch_id"].astype(str) == str(batch_id)].copy()
    if batch_events.empty:
        return batch_events
    batch_events["parsed_timestamp"] = pd.to_datetime(batch_events["timestamp"], errors="coerce")
    batch_events["_sort_timestamp"] = batch_events["parsed_timestamp"].fillna(pd.Timestamp.max)
    batch_events = batch_events.sort_values(["_sort_timestamp", "event_id"], na_position="last").reset_index(drop=True)
    batch_events["sequence"] = range(1, len(batch_events) + 1)
    batch_events["violation_severity"] = ""
    if violations_df is not None and not violations_df.empty:
        severity_by_event = _violation_severity_by_event(violations_df[violations_df["batch_id"].astype(str) == str(batch_id)])
        batch_events["violation_severity"] = batch_events["event_id"].astype(str).map(severity_by_event).fillna("")
    return batch_events.drop(columns=["_sort_timestamp"])


def calculate_timeline_duration(prepared_events: pd.DataFrame) -> pd.Timedelta | None:
    """Calculate duration between first and last valid event timestamps."""
    if prepared_events.empty or "parsed_timestamp" not in prepared_events.columns:
        return None
    valid = prepared_events["parsed_timestamp"].dropna()
    if valid.empty:
        return None
    return valid.max() - valid.min()


def extract_custody_route(prepared_events: pd.DataFrame) -> list[str]:
    """Extract ordered unique custody nodes from event rows."""
    route: list[str] = []
    if prepared_events.empty or "node_id" not in prepared_events.columns:
        return route
    for value in prepared_events["node_id"]:
        node_id = _clean_scalar(value)
        if node_id and node_id not in route:
            route.append(node_id)
    return route


def summarize_violations(violations_df: pd.DataFrame, batch_id: str) -> dict[str, Any]:
    """Summarize custody-rule violations for one batch."""
    if violations_df.empty or "batch_id" not in violations_df.columns:
        batch_violations = pd.DataFrame()
    else:
        batch_violations = violations_df[violations_df["batch_id"].astype(str) == str(batch_id)].copy()
    if batch_violations.empty:
        return {
            "total": 0,
            "high_severity": 0,
            "counts_by_rule": pd.DataFrame(columns=["rule_name", "count"]),
            "counts_by_severity": pd.DataFrame(columns=["severity", "count"]),
            "rows": batch_violations,
        }
    severity = batch_violations.get("severity", pd.Series([], dtype=str)).astype(str).str.lower()
    counts_by_rule = (
        batch_violations["rule_name"].fillna("unknown").astype(str).value_counts().rename_axis("rule_name").reset_index(name="count")
        if "rule_name" in batch_violations.columns
        else pd.DataFrame(columns=["rule_name", "count"])
    )
    counts_by_severity = severity.value_counts().rename_axis("severity").reset_index(name="count")
    return {
        "total": int(len(batch_violations)),
        "high_severity": int((severity == "high").sum()),
        "counts_by_rule": counts_by_rule,
        "counts_by_severity": counts_by_severity,
        "rows": batch_violations.reset_index(drop=True),
    }


def sort_source_leads(source_df: pd.DataFrame, batch_id: str) -> pd.DataFrame:
    """Filter and order source-suspect leads for a batch."""
    if source_df.empty or "batch_id" not in source_df.columns:
        return pd.DataFrame()
    leads = source_df[source_df["batch_id"].astype(str) == str(batch_id)].copy()
    if leads.empty:
        return leads
    leads["rank"] = pd.to_numeric(leads["rank"], errors="coerce")
    leads["suspect_score"] = pd.to_numeric(leads["suspect_score"], errors="coerce")
    return leads.sort_values(["rank", "suspect_score", "suspect_node_id"], ascending=[True, False, True]).reset_index(drop=True)


def build_batch_metadata(batches_df: pd.DataFrame, batch_id: str) -> dict[str, Any]:
    """Return displayable operational metadata for a selected batch."""
    if batches_df.empty or "batch_id" not in batches_df.columns:
        return {}
    row_df = batches_df[batches_df["batch_id"].astype(str) == str(batch_id)]
    if row_df.empty:
        return {}
    row = row_df.iloc[0].to_dict()
    return {METADATA_LABELS[key]: _clean_scalar(row.get(key)) for key in METADATA_LABELS if key in row and _clean_scalar(row.get(key))}


def calculate_risk_percentile(plan_df: pd.DataFrame, selected_batch_id: str) -> float | None:
    """Calculate risk-score percentile among operational batches."""
    if plan_df.empty:
        return None
    selected = plan_df[plan_df["batch_id"] == selected_batch_id]
    if selected.empty:
        return None
    score = float(selected.iloc[0]["gnn_risk_score"])
    return float((plan_df["gnn_risk_score"] <= score).mean())


def build_investigation_packet(
    selected_row: dict[str, Any],
    metadata: dict[str, Any],
    events_df: pd.DataFrame,
    violations_df: pd.DataFrame,
    source_leads_df: pd.DataFrame,
    report_info: dict[str, Any],
    evidence_item_count: int | None,
) -> dict[str, Any]:
    """Build a ground-truth-free operational investigation packet."""
    packet = {
        "batch_id": str(selected_row.get("batch_id", "")),
        "metadata": metadata,
        "risk": {
            "gnn_risk_score": _json_safe_float(selected_row.get("gnn_risk_score")),
            "risk_band": str(selected_row.get("risk_band", "")),
            "gnn_prediction": bool(selected_row.get("gnn_prediction", False)),
            "inspection_rank": int(selected_row.get("inspection_rank", 0)),
            "selected_under_default_budget": bool(selected_row.get("selected_under_default_budget", False)),
        },
        "timeline_events": _records_without_forbidden(events_df),
        "custody_violations": _records_without_forbidden(violations_df),
        "ranked_source_suspects": _records_without_forbidden(source_leads_df),
        "report_files": {
            "investigation_report": report_info.get("report_path"),
            "consumer_summary": report_info.get("consumer_summary_path"),
            "evidence_json": report_info.get("evidence_path"),
        },
        "evidence_item_count": evidence_item_count,
        "disclaimer": "Operational investigation packet. Model scores and ranked suspects are investigative signals, not proof.",
    }
    _reject_forbidden_recursive(packet)
    return packet


def validate_report_path(path_value: Any, project_root: Path) -> Path | None:
    """Validate a local report path from the manifest."""
    path_text = _clean_scalar(path_value)
    if not path_text:
        return None
    candidate = Path(path_text)
    resolved = candidate if candidate.is_absolute() else project_root / candidate
    try:
        resolved = resolved.resolve()
        reports_root = (project_root / "results" / "reports").resolve()
    except OSError:
        return None
    if reports_root not in resolved.parents and resolved != reports_root:
        return None
    return resolved


def load_text_artifact(path_value: Any, project_root: Path) -> dict[str, Any]:
    """Safely load a report text artifact."""
    resolved = validate_report_path(path_value, project_root)
    if resolved is None or not resolved.exists():
        return {"exists": False, "text": "", "error": None, "path": str(path_value or "")}
    try:
        return {"exists": True, "text": resolved.read_text(encoding="utf-8"), "error": None, "path": str(resolved)}
    except OSError as exc:
        return {"exists": True, "text": "", "error": str(exc), "path": str(resolved)}


def load_evidence_json_artifact(path_value: Any, project_root: Path) -> dict[str, Any]:
    """Safely load evidence JSON while rejecting forbidden fields."""
    resolved = validate_report_path(path_value, project_root)
    if resolved is None or not resolved.exists():
        return {"exists": False, "data": {}, "error": None, "path": str(path_value or "")}
    try:
        data = json.loads(resolved.read_text(encoding="utf-8"))
        _reject_forbidden_recursive(data)
        return {"exists": True, "data": data, "error": None, "path": str(resolved)}
    except json.JSONDecodeError as exc:
        return {"exists": True, "data": {}, "error": f"Malformed evidence JSON: {exc.msg}", "path": str(resolved)}
    except (OSError, ValueError) as exc:
        return {"exists": True, "data": {}, "error": str(exc), "path": str(resolved)}


def build_timeline_figure(events_df: pd.DataFrame) -> Any:
    """Create an interactive custody event timeline."""
    if not PLOTLY_AVAILABLE or events_df.empty:
        return None
    valid = events_df.dropna(subset=["parsed_timestamp"]).copy()
    if valid.empty:
        return None
    valid["hover"] = valid.apply(_event_hover_text, axis=1)
    fig = px.scatter(
        valid,
        x="parsed_timestamp",
        y="event_type",
        color="event_type",
        hover_name="event_id" if "event_id" in valid.columns else None,
        hover_data={"parsed_timestamp": True, "event_type": True, "node_id": True, "hover": True},
        labels={"parsed_timestamp": "Timestamp", "event_type": "Event Type"},
    )
    fig.update_traces(marker={"size": 12, "line": {"width": 1, "color": "#e5edf5"}})
    _style_figure(fig, "Chronological Custody Timeline", x_title="Timestamp", y_title="Event Type")
    return fig


def build_route_figure(events_df: pd.DataFrame) -> Any:
    """Create an observed route-flow visualization."""
    if not PLOTLY_AVAILABLE or events_df.empty:
        return None
    route = extract_custody_route(events_df)
    if not route:
        return None
    route_df = pd.DataFrame({"node_id": route, "position": list(range(1, len(route) + 1)), "y": [0] * len(route)})
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=route_df["position"],
            y=route_df["y"],
            mode="lines+markers+text",
            text=route_df["node_id"],
            textposition="top center",
            marker={"size": 16, "color": "#2dd4bf", "line": {"width": 1, "color": "#e5edf5"}},
            line={"color": "#38bdf8", "width": 2},
            hovertemplate="Observed node: %{text}<br>Route position: %{x}<extra></extra>",
        )
    )
    if len(route) > 1:
        for index in range(1, len(route)):
            fig.add_annotation(
                x=index + 0.5,
                y=0,
                text="→",
                showarrow=False,
                font={"color": "#9aa8b7", "size": 18},
            )
    fig.update_yaxes(visible=False)
    fig.update_xaxes(visible=False)
    _style_figure(fig, "Observed Custody Route")
    return fig


def build_violation_figure(summary: dict[str, Any]) -> Any:
    """Create a compact violation breakdown chart."""
    if not PLOTLY_AVAILABLE or int(summary.get("total", 0)) == 0:
        return None
    rule_df = summary["counts_by_rule"].copy()
    severity_df = summary["counts_by_severity"].copy()
    fig = go.Figure()
    if not rule_df.empty:
        fig.add_trace(
            go.Bar(
                x=rule_df["count"],
                y=rule_df["rule_name"],
                orientation="h",
                name="Rule",
                marker={"color": "#2dd4bf"},
                hovertemplate="Rule: %{y}<br>Count: %{x}<extra></extra>",
            )
        )
    if not severity_df.empty:
        fig.add_trace(
            go.Bar(
                x=severity_df["count"],
                y=severity_df["severity"],
                orientation="h",
                name="Severity",
                marker={"color": "#f59e0b"},
                hovertemplate="Severity: %{y}<br>Count: %{x}<extra></extra>",
            )
        )
    _style_figure(fig, "Custody Violation Breakdown", x_title="Count")
    return fig


def build_source_lead_figure(leads_df: pd.DataFrame) -> Any:
    """Create a top-ten source-lead score chart."""
    if not PLOTLY_AVAILABLE or leads_df.empty:
        return None
    chart_df = leads_df.head(10).copy()
    chart_df["label"] = chart_df["suspect_node_id"].astype(str) + " | rank " + chart_df["rank"].astype(int).astype(str)
    colors = ["#2dd4bf" if int(rank) == 1 else "#64748b" for rank in chart_df["rank"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=chart_df["suspect_score"],
                y=chart_df["label"],
                orientation="h",
                marker={"color": colors},
                customdata=chart_df[["suspect_role", "rank", "on_path"]],
                hovertemplate=(
                    "Node: %{y}<br>Score: %{x:.4f}<br>Role: %{customdata[0]}"
                    "<br>Rank: %{customdata[1]}<br>On path: %{customdata[2]}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(yaxis={"autorange": "reversed"}, xaxis={"range": [0, 1]})
    _style_figure(fig, "Ranked Source Leads", x_title="Suspect score")
    return fig


def build_source_component_figure(candidate: pd.Series | dict[str, Any]) -> Any:
    """Create source-lead component bars for a selected candidate."""
    if not PLOTLY_AVAILABLE or candidate is None:
        return None
    values = {
        "Embedding similarity": _to_float(candidate.get("embedding_similarity")),
        "Actor risk": _to_float(candidate.get("actor_risk")),
        "Violation signal": _to_float(candidate.get("violation_signal")),
        "Path proximity": _to_float(candidate.get("path_proximity")),
        "On path": 1.0 if _to_bool(candidate.get("on_path")) else 0.0,
    }
    component_df = pd.DataFrame(
        [{"component": key, "value": min(max(value or 0.0, 0.0), 1.0)} for key, value in values.items()]
    )
    fig = px.bar(component_df, x="value", y="component", orientation="h", labels={"value": "Component value", "component": ""})
    fig.update_traces(marker_color="#2dd4bf", hovertemplate="%{y}: %{x:.4f}<extra></extra>")
    fig.update_layout(xaxis={"range": [0, 1]})
    _style_figure(fig, "Scoring Explanation", x_title="Value")
    return fig


def render_batch_investigation(data: dict[str, Any]) -> None:
    """Render the Batch Investigation dashboard page."""
    import streamlit as st

    _render_header()
    for error in data.get("errors", []):
        st.warning(f"{error['relative_path']}: {error['error_message']}")

    operations = data.get("operations", {})
    raw_plan = operations.get("inspection_plan", pd.DataFrame())
    if not isinstance(raw_plan, pd.DataFrame) or raw_plan.empty:
        st.warning("Inspection-plan artifact is unavailable. Batch investigation needs data/inspection_plan.csv.")
        return

    try:
        plan_df = prepare_inspection_plan(raw_plan)
        events_df = operations.get("events", pd.DataFrame()).copy()
        batches_df = operations.get("batches", pd.DataFrame()).copy()
        violations_df = operations.get("violations", pd.DataFrame()).copy()
        source_df = operations.get("source_suspects", pd.DataFrame()).copy()
        manifest_df = operations.get("report_manifest", pd.DataFrame()).copy()
        check_forbidden_columns(batches_df, "batches")
        check_forbidden_columns(events_df, "events")
        check_forbidden_columns(violations_df, "violations")
        validate_source_suspects(source_df)
        event_warnings = validate_events(events_df)
    except ValueError as exc:
        st.error(str(exc))
        return

    for warning in event_warnings:
        st.warning(warning)

    filtered = _render_selection_controls(st, plan_df)
    if filtered.empty:
        st.info("No batches match the current investigation filters.")
        return

    selected_batch_id = _resolve_selected_batch(st, filtered)
    selected_row = filtered[filtered["batch_id"] == selected_batch_id].iloc[0]
    _render_command_bar(selected_row)

    selected_events = prepare_events_for_batch(events_df, selected_batch_id, violations_df)
    violation_summary = summarize_violations(violations_df, selected_batch_id)
    source_leads = sort_source_leads(source_df, selected_batch_id)
    metadata = build_batch_metadata(batches_df, selected_batch_id)
    percentile = calculate_risk_percentile(plan_df, selected_batch_id)
    report_info = _report_info_for_batch(manifest_df, selected_batch_id)
    project_root = Path(data.get("project_root", Path.cwd()))

    tabs = st.tabs(["Overview", "Custody Journey", "Source Leads", "Grounded Report"])
    with tabs[0]:
        _render_overview_tab(
            selected_batch_id,
            selected_row,
            metadata,
            selected_events,
            violation_summary,
            source_leads,
            percentile,
        )
    with tabs[1]:
        _render_custody_tab(selected_events, violation_summary)
    with tabs[2]:
        _render_source_tab(source_leads)
    with tabs[3]:
        evidence_result = _render_report_tab(st, report_info, project_root)

    _render_packet_download(
        selected_row,
        metadata,
        selected_events,
        violation_summary["rows"],
        source_leads,
        report_info,
        evidence_result,
    )


def _render_header() -> None:
    from dashboard.components.layout import render_page_header

    render_page_header(
        eyebrow="ANALYST INVESTIGATION CONSOLE",
        title="Batch Investigation",
        description="Evidence-driven examination of model-prioritized pharmaceutical batches and their custody journeys.",
        badges=["Operational Evidence", "GraphSAGE Risk", "Source Leads", "Grounded Reports"],
        notice="Model scores and ranked suspects are investigative signals, not proof of counterfeit activity or misconduct.",
    )


def _render_selection_controls(st: Any, plan_df: pd.DataFrame) -> pd.DataFrame:
    _ensure_session_defaults(st)
    st.markdown('<div class="pg-section-title">Batch Selection</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns([1.4, 0.9, 1.4, 1.4])
    with col1:
        search_text = st.text_input("Batch search", key="batch_search", placeholder="Partial batch ID")
    with col2:
        split_filter = st.selectbox("Split", SPLIT_OPTIONS, key="batch_split_filter")
    with col3:
        risk_bands = st.multiselect("Risk bands", RISK_BANDS, key="batch_risk_bands")
    with col4:
        inspection_filter = st.selectbox("Inspection filter", INSPECTION_FILTERS, key="batch_inspection_filter")

    filtered = filter_available_batches(
        plan_df,
        search_text=search_text,
        split_filter=split_filter,
        risk_bands=risk_bands or RISK_BANDS,
        inspection_filter=inspection_filter,
    )
    return filtered


def _resolve_selected_batch(st: Any, filtered: pd.DataFrame) -> str:
    batch_ids = filtered["batch_id"].astype(str).tolist()
    current = st.session_state.get("batch_selected_id")
    if current not in batch_ids:
        current = select_default_batch(filtered)
        st.session_state["batch_selected_id"] = current

    previous_col, selector_col, next_col = st.columns([0.7, 3.0, 0.7])
    with previous_col:
        if st.button("Previous", key="batch_previous"):
            st.session_state["batch_selected_id"] = move_batch_selection(batch_ids, current, "previous")
            st.rerun()
    with next_col:
        if st.button("Next", key="batch_next"):
            st.session_state["batch_selected_id"] = move_batch_selection(batch_ids, current, "next")
            st.rerun()

    option_labels = {row["batch_id"]: _batch_option_label(row) for _, row in filtered.iterrows()}
    with selector_col:
        selected = st.selectbox(
            "Selected batch",
            batch_ids,
            index=batch_ids.index(st.session_state["batch_selected_id"]),
            format_func=lambda value: option_labels.get(value, value),
            key="batch_selector_widget",
        )
    st.session_state["batch_selected_id"] = selected
    return selected


def _render_command_bar(selected_row: pd.Series) -> None:
    import streamlit as st

    recommendation = _recommendation_for_band(str(selected_row["risk_band"]))
    cards = [
        ("Batch ID", str(selected_row["batch_id"]), "Selected operational batch."),
        ("Split", str(selected_row["split"]), "Frozen train/validation/test split."),
        ("GraphSAGE risk", _format_score(selected_row["gnn_risk_score"]), "Model prioritization score."),
        ("Risk band", str(selected_row["risk_band"]), recommendation),
        ("Model flag", _yes_no(selected_row["gnn_prediction"]), "GraphSAGE prediction signal."),
        ("Inspection rank", str(int(selected_row["inspection_rank"])), "Global operational plan rank."),
        ("Default budget", _yes_no(selected_row["selected_under_default_budget"]), "Selected under default inspection budget."),
    ]
    st.markdown('<div class="pg-section-title">Selected Batch Command Bar</div>', unsafe_allow_html=True)
    columns = st.columns(4)
    for index, (title, value, caption) in enumerate(cards):
        with columns[index % 4]:
            _render_card(st, title, value, caption)


def _render_overview_tab(
    batch_id: str,
    selected_row: pd.Series,
    metadata: dict[str, Any],
    events_df: pd.DataFrame,
    violation_summary: dict[str, Any],
    source_leads: pd.DataFrame,
    percentile: float | None,
) -> None:
    import streamlit as st

    st.markdown('<div class="pg-section-title">Batch Metadata</div>', unsafe_allow_html=True)
    if metadata:
        _render_key_value_grid(metadata)
    else:
        st.info("No optional batch metadata is available for this batch.")

    duration = calculate_timeline_duration(events_df)
    latest = _latest_event_timestamp(events_df)
    summary_cards = [
        ("Total recorded events", str(len(events_df)), "Custody events for selected batch."),
        ("Total custody violations", str(violation_summary["total"]), "Recorded rule violations."),
        ("High-severity violations", str(violation_summary["high_severity"]), "High-severity custody signals."),
        ("Ranked source leads", str(len(source_leads)), "Operational suspect rankings available."),
        ("Timeline duration", _format_timedelta(duration), "First to last valid event timestamp."),
        ("Latest recorded event", latest, "Most recent valid event timestamp."),
    ]
    st.markdown('<div class="pg-section-title">Investigation Summary</div>', unsafe_allow_html=True)
    _render_card_rows(summary_cards, columns_per_row=3)

    context_cards = [
        ("GraphSAGE risk score", _format_score(selected_row["gnn_risk_score"]), "Displayed model score."),
        ("Model prediction", _yes_no(selected_row["gnn_prediction"]), "Model-flagged for review."),
        ("Global inspection rank", str(int(selected_row["inspection_rank"])), "Operational inspection ordering."),
        ("Default budget selection", _yes_no(selected_row["selected_under_default_budget"]), "Top budget queue membership."),
        ("Risk percentile", _format_percentile(percentile), "Percentile among operational batch risk scores."),
    ]
    st.markdown('<div class="pg-section-title">Risk and Inspection Context</div>', unsafe_allow_html=True)
    _render_card_rows(context_cards, columns_per_row=3)

    st.markdown('<div class="pg-section-title">Integrity Signal Breakdown</div>', unsafe_allow_html=True)
    if int(violation_summary["total"]) == 0:
        st.info("No custody-rule violations are recorded for this batch.")
    else:
        fig = build_violation_figure(violation_summary)
        if fig is None:
            st.dataframe(violation_summary["counts_by_rule"], hide_index=True, width="stretch")
        else:
            st.plotly_chart(fig, width="stretch")

    note = (
        f"This batch has a {selected_row['risk_band'].lower()} model-risk score, contains {len(events_df)} custody events, "
        f"and has {violation_summary['total']} recorded custody-rule violations. It is currently ranked "
        f"{int(selected_row['inspection_rank'])} in the operational inspection plan."
    )
    _render_card(st, "Deterministic analyst note", "", note)


def _render_custody_tab(events_df: pd.DataFrame, violation_summary: dict[str, Any]) -> None:
    import streamlit as st

    if events_df.empty:
        st.info("No custody events are recorded for this batch.")
        return
    left, right = st.columns(2)
    with left:
        fig = build_timeline_figure(events_df)
        if fig is None:
            st.info("Timeline chart is unavailable because timestamps are missing or Plotly is unavailable.")
        else:
            st.plotly_chart(fig, width="stretch")
    with right:
        fig = build_route_figure(events_df)
        if fig is None:
            st.info("Custody route visualization is unavailable for this batch.")
        else:
            st.plotly_chart(fig, width="stretch")

    st.markdown('<div class="pg-section-title">Event Ledger</div>', unsafe_allow_html=True)
    st.dataframe(_format_event_table(events_df), hide_index=True, width="stretch")

    if int(violation_summary["total"]) > 0:
        st.markdown('<div class="pg-section-title">Violation Overlay</div>', unsafe_allow_html=True)
        st.dataframe(_format_violation_table(violation_summary["rows"]), hide_index=True, width="stretch")


def _render_source_tab(source_leads: pd.DataFrame) -> None:
    import streamlit as st

    st.markdown(
        '<div class="pg-disclaimer">Ranked source candidates are investigative leads and do not establish misconduct.</div>',
        unsafe_allow_html=True,
    )
    if source_leads.empty:
        st.info("No ranked source leads are available for this batch.")
        return
    top = source_leads.iloc[0]
    cards = [
        ("Ranked leads", str(len(source_leads)), "Candidate rows for this batch."),
        ("Highest suspect score", _format_score(top.get("suspect_score")), "Top-ranked candidate score."),
        ("On-path candidates", str(int(source_leads.get("on_path", pd.Series(dtype=float)).map(_to_bool).sum())), "Candidates observed on the custody path."),
        ("Top lead role", _clean_scalar(top.get("suspect_role")) or "Unavailable", "Role of the top-ranked lead."),
    ]
    _render_card_rows(cards, columns_per_row=4)
    fig = build_source_lead_figure(source_leads)
    if fig is None:
        st.info("Source-lead chart is unavailable because Plotly is unavailable.")
    else:
        st.plotly_chart(fig, width="stretch")
    st.dataframe(_format_source_table(source_leads), hide_index=True, width="stretch")

    selected_node = st.selectbox(
        "Suspect candidate for scoring explanation",
        source_leads["suspect_node_id"].astype(str).tolist(),
        key="source_component_candidate",
    )
    selected_candidate = source_leads[source_leads["suspect_node_id"].astype(str) == selected_node].iloc[0]
    fig = build_source_component_figure(selected_candidate)
    if fig is None:
        _render_component_values(selected_candidate)
    else:
        st.plotly_chart(fig, width="stretch")
    st.caption("These component values explain the ranking score; they do not establish causal proof.")


def _render_report_tab(st: Any, report_info: dict[str, Any], project_root: Path) -> dict[str, Any]:
    if not report_info:
        st.info("No grounded report manifest entry is available for this batch.")
        return {"exists": False, "data": {}, "error": None}

    report = load_text_artifact(report_info.get("report_path"), project_root)
    consumer = load_text_artifact(report_info.get("consumer_summary_path"), project_root)
    evidence = load_evidence_json_artifact(report_info.get("evidence_path"), project_root)

    st.markdown('<div class="pg-section-title">Grounding Status</div>', unsafe_allow_html=True)
    status_fields = {
        "Requested mode": report_info.get("requested_mode"),
        "Used mode": report_info.get("used_mode"),
        "LLM fallback used": _yes_no(report_info.get("llm_fallback_used")),
        "Structural fallback used": _yes_no(report_info.get("structural_fallback_used")),
        "Citation count": report_info.get("citation_count"),
        "Evidence items": report_info.get("evidence_item_count"),
    }
    _render_key_value_grid({key: _clean_scalar(value) for key, value in status_fields.items() if _clean_scalar(value)})

    if report["exists"] and report["text"]:
        st.markdown('<div class="pg-section-title">Investigation Report</div>', unsafe_allow_html=True)
        st.markdown(report["text"])
        st.download_button(
            "Download investigation Markdown",
            data=report["text"].encode("utf-8"),
            file_name=Path(report_info.get("report_path", "investigation.md")).name,
            mime="text/markdown",
        )
    else:
        st.info("Investigation report file is not available for this batch.")

    if consumer["exists"] and consumer["text"]:
        st.markdown('<div class="pg-section-title">Consumer Summary</div>', unsafe_allow_html=True)
        _render_card(st, "Consumer summary", "", consumer["text"])
        st.download_button(
            "Download consumer summary",
            data=consumer["text"].encode("utf-8"),
            file_name=Path(report_info.get("consumer_summary_path", "consumer.txt")).name,
            mime="text/plain",
        )
    else:
        st.info("Consumer summary file is not available for this batch.")

    st.markdown('<div class="pg-section-title">Evidence Explorer</div>', unsafe_allow_html=True)
    if evidence["error"]:
        st.warning(evidence["error"])
    elif evidence["exists"]:
        _render_evidence_explorer(st, evidence["data"])
        st.download_button(
            "Download evidence JSON",
            data=json.dumps(evidence["data"], indent=2, sort_keys=True).encode("utf-8"),
            file_name=Path(report_info.get("evidence_path", "evidence.json")).name,
            mime="application/json",
        )
    else:
        st.info("Evidence JSON is not available for this batch.")
    return evidence


def _render_packet_download(
    selected_row: pd.Series,
    metadata: dict[str, Any],
    events_df: pd.DataFrame,
    violations_df: pd.DataFrame,
    source_leads: pd.DataFrame,
    report_info: dict[str, Any],
    evidence_result: dict[str, Any],
) -> None:
    import streamlit as st

    evidence_count = _evidence_item_count(evidence_result.get("data", {})) if evidence_result else None
    packet = build_investigation_packet(
        selected_row.to_dict(),
        metadata,
        events_df,
        violations_df,
        source_leads,
        report_info,
        evidence_count,
    )
    batch_id = str(selected_row["batch_id"])
    st.markdown('<div class="pg-section-title">Operational Investigation Packet</div>', unsafe_allow_html=True)
    st.download_button(
        "Download Investigation Packet",
        data=json.dumps(packet, indent=2, sort_keys=True, default=str).encode("utf-8"),
        file_name=f"{batch_id}_investigation_packet.json",
        mime="application/json",
    )


def _ensure_session_defaults(st: Any) -> None:
    st.session_state.setdefault("batch_search", "")
    st.session_state.setdefault("batch_split_filter", "All")
    st.session_state.setdefault("batch_risk_bands", RISK_BANDS.copy())
    st.session_state.setdefault("batch_inspection_filter", "All batches")


def _batch_option_label(row: pd.Series) -> str:
    return (
        f"{row['batch_id']} | Risk {float(row['gnn_risk_score']):.4f} | "
        f"Rank {int(row['inspection_rank'])} | {row['split']}"
    )


def _recommendation_for_band(risk_band: str) -> str:
    return {
        "Critical": "Immediate inspection review",
        "High": "Priority investigation",
        "Medium": "Enhanced monitoring",
        "Low": "Routine monitoring",
    }.get(risk_band, "Routine monitoring")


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


def _render_card_rows(cards: list[tuple[str, str, str]], columns_per_row: int) -> None:
    import streamlit as st

    for start in range(0, len(cards), columns_per_row):
        row_cards = cards[start : start + columns_per_row]
        columns = st.columns(columns_per_row)
        for column, (title, value, caption) in zip(columns, row_cards):
            with column:
                _render_card(st, title, value, caption)


def _render_key_value_grid(values: dict[str, Any]) -> None:
    import streamlit as st

    if not values:
        st.info("No values are available.")
        return
    cards = [(str(key), str(value), "") for key, value in values.items()]
    _render_card_rows(cards, columns_per_row=3)


def _render_evidence_explorer(st: Any, evidence_data: dict[str, Any]) -> None:
    items = evidence_data.get("evidence_items", [])
    if not isinstance(items, list):
        items = []
    type_counts = pd.Series([item.get("evidence_type", "unknown") for item in items]).value_counts()
    _render_card(st, "Evidence item count", str(len(items)), "Structured evidence pack items.")
    if not type_counts.empty:
        st.dataframe(type_counts.rename_axis("Evidence Type").reset_index(name="Count"), hide_index=True, width="stretch")
    for item in items:
        evidence_id = _clean_scalar(item.get("evidence_id") or item.get("id") or "Evidence")
        evidence_type = _clean_scalar(item.get("evidence_type") or "unknown")
        with st.expander(f"{evidence_id} | {evidence_type}"):
            facts = item.get("facts", item)
            safe_facts = _strip_forbidden(facts)
            st.json(safe_facts)


def _render_component_values(candidate: pd.Series) -> None:
    import streamlit as st

    fields = {
        "Embedding similarity": candidate.get("embedding_similarity"),
        "Actor risk": candidate.get("actor_risk"),
        "Violation signal": candidate.get("violation_signal"),
        "Path proximity": candidate.get("path_proximity"),
        "On path": _yes_no(candidate.get("on_path")),
    }
    _render_key_value_grid({key: _format_score(value) if key != "On path" else value for key, value in fields.items()})


def _format_event_table(events_df: pd.DataFrame) -> pd.DataFrame:
    if events_df.empty:
        return pd.DataFrame()
    columns = {
        "sequence": "Sequence",
        "event_id": "Event ID",
        "timestamp": "Timestamp",
        "event_type": "Event Type",
        "node_id": "Node",
        "related_node_id": "Related Node",
        "shipment_id": "Shipment",
        "scan_count": "Scan Count",
        "temperature_c": "Temperature",
        "notes": "Notes",
        "violation_severity": "Violation",
    }
    existing = [column for column in columns if column in events_df.columns]
    display = events_df[existing].copy().rename(columns=columns)
    return display.map(_clean_scalar)


def _format_violation_table(violations_df: pd.DataFrame) -> pd.DataFrame:
    if violations_df.empty:
        return pd.DataFrame()
    columns = {
        "violation_id": "Violation ID",
        "rule_name": "Rule",
        "severity": "Severity",
        "node_id": "Node",
        "event_id": "Event ID",
        "related_event_id": "Related Event ID",
        "details": "Details",
    }
    existing = [column for column in columns if column in violations_df.columns]
    return violations_df[existing].copy().rename(columns=columns).map(_clean_scalar)


def _format_source_table(source_leads: pd.DataFrame) -> pd.DataFrame:
    columns = {
        "rank": "Rank",
        "suspect_node_id": "Suspect Node",
        "suspect_role": "Role",
        "suspect_score": "Suspect Score",
        "on_path": "On Path",
        "embedding_similarity": "Embedding Similarity",
        "actor_risk": "Actor Risk",
        "violation_signal": "Violation Signal",
        "path_proximity": "Path Proximity",
        "evidence_summary": "Evidence Summary",
    }
    existing = [column for column in columns if column in source_leads.columns]
    display = source_leads[existing].copy().rename(columns=columns)
    for column in ["Suspect Score", "Embedding Similarity", "Actor Risk", "Violation Signal", "Path Proximity"]:
        if column in display.columns:
            display[column] = pd.to_numeric(display[column], errors="coerce").map(_format_score)
    if "On Path" in display.columns:
        display["On Path"] = display["On Path"].map(_yes_no)
    return display.map(_clean_scalar)


def _report_info_for_batch(manifest_df: pd.DataFrame, batch_id: str) -> dict[str, Any]:
    if manifest_df.empty or "batch_id" not in manifest_df.columns:
        return {}
    check_forbidden_columns(manifest_df, "report manifest")
    row_df = manifest_df[manifest_df["batch_id"].astype(str) == str(batch_id)]
    if row_df.empty:
        return {}
    return _strip_forbidden(row_df.iloc[0].to_dict())


def _latest_event_timestamp(events_df: pd.DataFrame) -> str:
    if events_df.empty or "parsed_timestamp" not in events_df.columns:
        return "Unavailable"
    valid = events_df["parsed_timestamp"].dropna()
    if valid.empty:
        return "Unavailable"
    return str(valid.max())


def _format_timedelta(value: pd.Timedelta | None) -> str:
    if value is None:
        return "Unavailable"
    total_seconds = int(value.total_seconds())
    days, remainder = divmod(total_seconds, 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, _ = divmod(remainder, 60)
    if days:
        return f"{days}d {hours}h {minutes}m"
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def _format_percentile(value: float | None) -> str:
    return "Unavailable" if value is None else f"{value * 100:.1f}%"


def _format_score(value: Any) -> str:
    numeric = _to_float(value)
    return "Unavailable" if numeric is None else f"{numeric:.4f}"


def _style_figure(fig: Any, title: str, x_title: str | None = None, y_title: str | None = None) -> None:
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5edf5"},
        margin={"l": 10, "r": 10, "t": 55, "b": 30},
        legend_title_text="",
        xaxis={"title": x_title, "gridcolor": "rgba(148, 163, 184, 0.14)"},
        yaxis={"title": y_title, "gridcolor": "rgba(148, 163, 184, 0.14)"},
    )


def _event_hover_text(row: pd.Series) -> str:
    fields = ["node_id", "related_node_id", "shipment_id", "scan_count", "temperature_c", "notes", "violation_severity"]
    return "<br>".join(f"{field}: {_clean_scalar(row.get(field))}" for field in fields if _clean_scalar(row.get(field)))


def _violation_severity_by_event(violations_df: pd.DataFrame) -> dict[str, str]:
    severity_by_event: dict[str, str] = {}
    for _, row in violations_df.iterrows():
        severity = _clean_scalar(row.get("severity")).lower() or "unknown"
        for column in ["event_id", "related_event_id"]:
            event_id = _clean_scalar(row.get(column))
            if not event_id:
                continue
            existing = severity_by_event.get(event_id, "unknown")
            if SEVERITY_ORDER.get(severity, 0) >= SEVERITY_ORDER.get(existing, 0):
                severity_by_event[event_id] = severity
    return severity_by_event


def _records_without_forbidden(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    return [_strip_forbidden(record) for record in df.drop(columns=list(FORBIDDEN_COLUMNS.intersection(df.columns)), errors="ignore").to_dict("records")]


def _strip_forbidden(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip_forbidden(item) for key, item in value.items() if key not in FORBIDDEN_COLUMNS}
    if isinstance(value, list):
        return [_strip_forbidden(item) for item in value]
    if pd.isna(value) if not isinstance(value, (dict, list, tuple, set)) else False:
        return None
    return value


def _reject_forbidden_recursive(value: Any) -> None:
    if isinstance(value, dict):
        forbidden = FORBIDDEN_COLUMNS.intersection(value.keys())
        if forbidden:
            raise ValueError(f"Forbidden field(s) found: {sorted(forbidden)}")
        for item in value.values():
            _reject_forbidden_recursive(item)
    elif isinstance(value, list):
        for item in value:
            _reject_forbidden_recursive(item)


def _evidence_item_count(evidence_data: dict[str, Any]) -> int | None:
    items = evidence_data.get("evidence_items") if isinstance(evidence_data, dict) else None
    return len(items) if isinstance(items, list) else None


def _json_safe_float(value: Any) -> float | None:
    numeric = _to_float(value)
    return None if numeric is None else float(numeric)


def _to_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(numeric):
        return None
    return numeric


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    return str(value).strip().lower() in {"true", "1", "yes", "y", "selected"}


def _yes_no(value: Any) -> str:
    return "Yes" if _to_bool(value) else "No"


def _clean_scalar(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)
