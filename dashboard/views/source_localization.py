"""Source Localization Intelligence dashboard view."""

from __future__ import annotations

import json
from html import escape
from math import isfinite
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


FORBIDDEN_COLUMNS = {
    "true_source_node_id",
    "is_true_source",
    "batch_authenticity",
    "attack_types",
    "inspection_priority",
    "node_risk_label",
    "edge_risk_label",
    "y_true",
    "is_counterfeit",
}
SOURCE_REQUIRED_COLUMNS = {"batch_id", "rank", "suspect_node_id", "suspect_role", "suspect_score", "on_path"}
VALIDATION_PROFILE_REQUIRED_COLUMNS = {
    "profile",
    "candidate_coverage",
    "top1_accuracy",
    "top3_accuracy",
    "top5_accuracy",
    "mrr",
    "selected",
}
METRIC_LABELS = {
    "top1_accuracy": "Top-1",
    "top3_accuracy": "Top-3",
    "top5_accuracy": "Top-5",
    "mean_reciprocal_rank": "MRR",
}
RANDOM_KEYS = {
    "top1_accuracy": "random_top1_accuracy",
    "top3_accuracy": "random_top3_accuracy",
    "top5_accuracy": "random_top5_accuracy",
    "mean_reciprocal_rank": "random_mrr",
}
IMPROVEMENT_KEYS = {
    "top1_accuracy": "localizer_minus_random_top1",
    "top3_accuracy": "localizer_minus_random_top3",
    "top5_accuracy": "localizer_minus_random_top5",
    "mean_reciprocal_rank": "localizer_minus_random_mrr",
}
COMPONENT_COLUMNS = ["embedding_similarity", "actor_risk", "violation_signal", "path_proximity", "on_path"]
NODE_METADATA_COLUMNS = [
    "node_id",
    "role",
    "region",
    "license_status",
    "years_active",
    "past_violation_count",
    "reputation_score",
    "incident_notes",
]


def check_forbidden_columns(df: pd.DataFrame, context: str) -> None:
    """Reject hidden labels and ground-truth-only fields."""
    forbidden = FORBIDDEN_COLUMNS.intersection(df.columns)
    if forbidden:
        raise ValueError(f"{context} contains forbidden columns: {sorted(forbidden)}")


def validate_localization_summary(summary: dict[str, Any]) -> list[str]:
    """Validate localization summary structure and return missing sections."""
    required = ["selected_profile", "test_metrics", "random_expected_baseline", "improvement_over_random"]
    return [section for section in required if section not in summary or not isinstance(summary.get(section), dict)]


def extract_metric(summary: dict[str, Any], section: str, key: str) -> float | None:
    """Safely extract a numeric metric from localization JSON."""
    value = summary.get(section, {}).get(key) if isinstance(summary.get(section), dict) else None
    return _to_float(value)


def extract_test_metrics(summary: dict[str, Any]) -> dict[str, float | None]:
    """Extract primary test metrics for display."""
    return {
        "candidate_coverage": extract_metric(summary, "test_metrics", "candidate_coverage"),
        "top1_accuracy": extract_metric(summary, "test_metrics", "top1_accuracy"),
        "top3_accuracy": extract_metric(summary, "test_metrics", "top3_accuracy"),
        "top5_accuracy": extract_metric(summary, "test_metrics", "top5_accuracy"),
        "mean_reciprocal_rank": extract_metric(summary, "test_metrics", "mean_reciprocal_rank"),
        "mean_candidate_count": extract_metric(summary, "test_metrics", "mean_candidate_count"),
        "evaluated_batch_count": extract_metric(summary, "test_metrics", "evaluated_batch_count"),
    }


def extract_random_metrics(summary: dict[str, Any]) -> dict[str, float | None]:
    """Extract expected random ranking metrics."""
    return {
        metric: extract_metric(summary, "random_expected_baseline", random_key)
        for metric, random_key in RANDOM_KEYS.items()
    }


def extract_improvement_metrics(summary: dict[str, Any]) -> dict[str, float | None]:
    """Extract absolute improvements over expected random ranking."""
    return {
        metric: extract_metric(summary, "improvement_over_random", improvement_key)
        for metric, improvement_key in IMPROVEMENT_KEYS.items()
    }


def build_proposed_vs_random_df(summary: dict[str, Any]) -> pd.DataFrame:
    """Build long-form proposed-versus-random metric data."""
    test_metrics = extract_test_metrics(summary)
    random_metrics = extract_random_metrics(summary)
    improvement_metrics = extract_improvement_metrics(summary)
    rows: list[dict[str, Any]] = []
    for key, label in METRIC_LABELS.items():
        proposed = test_metrics.get(key)
        random_value = random_metrics.get(key)
        improvement = improvement_metrics.get(key)
        if proposed is not None:
            rows.append({"metric": label, "method": "Proposed Localizer", "value": proposed, "absolute_improvement": improvement})
        if random_value is not None:
            rows.append({"metric": label, "method": "Expected Random Ranking", "value": random_value, "absolute_improvement": 0.0})
    return pd.DataFrame(rows, columns=["metric", "method", "value", "absolute_improvement"])


def validate_source_suspects(df: pd.DataFrame) -> None:
    """Validate operational source-suspect rows."""
    check_forbidden_columns(df, "source suspects")
    missing = SOURCE_REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Source suspects are missing required columns: {sorted(missing)}")
    if df["batch_id"].astype(str).str.strip().eq("").any():
        raise ValueError("source_suspects batch_id values must be non-empty.")
    if df["suspect_node_id"].astype(str).str.strip().eq("").any():
        raise ValueError("suspect_node_id values must be non-empty.")
    ranks = pd.to_numeric(df["rank"], errors="coerce")
    if ranks.isna().any() or not ranks.map(isfinite).all() or (ranks <= 0).any():
        raise ValueError("rank values must be positive numeric values.")
    scores = pd.to_numeric(df["suspect_score"], errors="coerce")
    if scores.isna().any() or not scores.map(isfinite).all() or not scores.between(0, 1).all():
        raise ValueError("suspect_score values must be finite numbers between 0 and 1.")


def normalize_on_path(value: Any) -> bool:
    """Convert on-path values to booleans safely."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    return str(value).strip().lower() in {"true", "1", "yes", "y", "on path", "selected"}


def prepare_source_suspects(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize operational source-suspect data."""
    validate_source_suspects(df)
    prepared = df.copy()
    prepared["batch_id"] = prepared["batch_id"].astype(str)
    prepared["suspect_node_id"] = prepared["suspect_node_id"].astype(str)
    prepared["suspect_role"] = prepared["suspect_role"].astype(str)
    prepared["rank"] = pd.to_numeric(prepared["rank"], errors="coerce").astype(int)
    prepared["suspect_score"] = pd.to_numeric(prepared["suspect_score"], errors="coerce")
    prepared["on_path"] = prepared["on_path"].map(normalize_on_path)
    for column in ["batch_risk_score", *COMPONENT_COLUMNS[:-1]]:
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    prepared = prepared.drop_duplicates().reset_index(drop=True)
    return prepared


def validate_validation_profiles(df: pd.DataFrame) -> list[str]:
    """Validate validation-profile CSV when available."""
    check_forbidden_columns(df, "validation profiles")
    if df.empty:
        return ["Validation profile comparison is unavailable."]
    missing = VALIDATION_PROFILE_REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Validation profiles are missing required columns: {sorted(missing)}")
    return []


def filter_source_leads(
    df: pd.DataFrame,
    batch_search: str = "",
    node_search: str = "",
    roles: list[str] | None = None,
    min_score: float = 0.0,
    on_path_filter: str = "All candidates",
    max_rank: int | None = None,
) -> pd.DataFrame:
    """Apply operational source-lead filters."""
    if df.empty:
        return df.copy()
    filtered = df.copy()
    if batch_search.strip():
        filtered = filtered[filtered["batch_id"].str.casefold().str.contains(batch_search.strip().casefold(), regex=False)]
    if node_search.strip():
        filtered = filtered[filtered["suspect_node_id"].str.casefold().str.contains(node_search.strip().casefold(), regex=False)]
    if roles:
        filtered = filtered[filtered["suspect_role"].isin(roles)]
    filtered = filtered[filtered["suspect_score"] >= float(min_score)]
    if on_path_filter == "On observed custody path":
        filtered = filtered[filtered["on_path"]]
    elif on_path_filter == "Upstream/off-path candidates":
        filtered = filtered[~filtered["on_path"]]
    if max_rank is not None:
        filtered = filtered[filtered["rank"] <= int(max_rank)]
    return filtered.reset_index(drop=True)


def aggregate_nodes(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate suspect-node recurrence and scoring statistics."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "suspect_node_id",
                "primary_suspect_role",
                "linked_batches",
                "mean_suspect_score",
                "maximum_suspect_score",
                "median_suspect_score",
                "minimum_rank",
                "mean_rank",
                "on_path_batch_count",
                "on_path_share",
            ]
        )
    grouped = df.groupby("suspect_node_id", dropna=False)
    records: list[dict[str, Any]] = []
    for node_id, group in grouped:
        role = group["suspect_role"].mode().sort_values().iloc[0] if not group["suspect_role"].mode().empty else ""
        linked_batches = int(group["batch_id"].nunique())
        on_path_batches = int(group[group["on_path"]]["batch_id"].nunique())
        records.append(
            {
                "suspect_node_id": str(node_id),
                "primary_suspect_role": str(role),
                "linked_batches": linked_batches,
                "mean_suspect_score": float(group["suspect_score"].mean()),
                "maximum_suspect_score": float(group["suspect_score"].max()),
                "median_suspect_score": float(group["suspect_score"].median()),
                "minimum_rank": int(group["rank"].min()),
                "mean_rank": float(group["rank"].mean()),
                "on_path_batch_count": on_path_batches,
                "on_path_share": float(on_path_batches / linked_batches) if linked_batches else 0.0,
            }
        )
    return pd.DataFrame(records).sort_values(
        ["mean_suspect_score", "linked_batches", "minimum_rank", "suspect_node_id"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)


def aggregate_roles(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate operational candidates by suspect role."""
    if df.empty:
        return pd.DataFrame(columns=["suspect_role", "candidate_records", "unique_candidate_nodes", "average_suspect_score"])
    grouped = df.groupby("suspect_role", dropna=False)
    return grouped.agg(
        candidate_records=("batch_id", "size"),
        unique_candidate_nodes=("suspect_node_id", "nunique"),
        average_suspect_score=("suspect_score", "mean"),
    ).reset_index()


def select_default_node(node_df: pd.DataFrame) -> str | None:
    """Select default node by score, recurrence, rank, and node id."""
    if node_df.empty:
        return None
    sorted_df = node_df.sort_values(
        ["mean_suspect_score", "linked_batches", "minimum_rank", "suspect_node_id"],
        ascending=[False, False, True, True],
    )
    return str(sorted_df.iloc[0]["suspect_node_id"])


def sort_linked_batches(df: pd.DataFrame, node_id: str) -> pd.DataFrame:
    """Sort batches linked to a selected suspect node."""
    linked = df[df["suspect_node_id"] == node_id].copy()
    if linked.empty:
        return linked
    return linked.sort_values(["suspect_score", "rank", "batch_id"], ascending=[False, True, True]).reset_index(drop=True)


def summarize_candidate_components(records_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize ranking component values for selected node records."""
    rows: list[dict[str, Any]] = []
    for column in COMPONENT_COLUMNS:
        if column not in records_df.columns:
            continue
        values = records_df[column].map(lambda value: 1.0 if column == "on_path" and normalize_on_path(value) else value)
        values = pd.to_numeric(values, errors="coerce").dropna()
        if values.empty:
            continue
        rows.extend(
            [
                {"component": _component_label(column), "statistic": "Mean", "value": float(values.mean())},
                {"component": _component_label(column), "statistic": "Median", "value": float(values.median())},
                {"component": _component_label(column), "statistic": "Maximum", "value": float(values.max())},
            ]
        )
    return pd.DataFrame(rows, columns=["component", "statistic", "value"])


def extract_custody_route(events_df: pd.DataFrame, batch_id: str) -> list[str]:
    """Extract ordered unique node IDs from batch events."""
    if events_df.empty or "batch_id" not in events_df.columns or "node_id" not in events_df.columns:
        return []
    batch_events = events_df[events_df["batch_id"].astype(str) == str(batch_id)].copy()
    if batch_events.empty:
        return []
    batch_events["parsed_timestamp"] = pd.to_datetime(batch_events.get("timestamp"), errors="coerce")
    batch_events["_sort"] = batch_events["parsed_timestamp"].fillna(pd.Timestamp.max)
    batch_events = batch_events.sort_values(["_sort", "event_id" if "event_id" in batch_events.columns else "node_id"])
    route: list[str] = []
    for value in batch_events["node_id"]:
        node = _clean_scalar(value)
        if node and node not in route:
            route.append(node)
    return route


def detect_node_route_position(route: list[str], node_id: str) -> dict[str, Any]:
    """Detect selected node presence and first route index."""
    if node_id in route:
        return {"on_route": True, "first_index": route.index(node_id) + 1}
    return {"on_route": False, "first_index": None}


def collect_unique_evidence_summaries(records_df: pd.DataFrame) -> dict[str, list[str]]:
    """Collect unique evidence summaries grouped by path status."""
    groups = {"on_path": [], "off_path": []}
    if records_df.empty or "evidence_summary" not in records_df.columns:
        return groups
    for _, row in records_df.iterrows():
        summary = _clean_scalar(row.get("evidence_summary"))
        if not summary:
            continue
        key = "on_path" if normalize_on_path(row.get("on_path")) else "off_path"
        if summary not in groups[key]:
            groups[key].append(summary)
    return groups


def safe_export_source_leads(df: pd.DataFrame) -> pd.DataFrame:
    """Return source leads safe for operational CSV export."""
    check_forbidden_columns(df, "source leads export")
    return df.drop(columns=list(FORBIDDEN_COLUMNS.intersection(df.columns)), errors="ignore").copy()


def build_node_packet(
    node_id: str,
    node_metadata: dict[str, Any],
    aggregate_row: dict[str, Any],
    linked_records: pd.DataFrame,
    component_summary: pd.DataFrame,
    route_context: dict[str, Any],
    evidence_summaries: dict[str, list[str]],
) -> dict[str, Any]:
    """Build a safe JSON packet for selected source-lead investigation."""
    packet = {
        "node_id": node_id,
        "node_metadata": _strip_forbidden(node_metadata),
        "aggregate_operational_statistics": _strip_forbidden(aggregate_row),
        "linked_batches": _strip_forbidden(linked_records.to_dict("records")),
        "candidate_ranking_components": _strip_forbidden(component_summary.to_dict("records")),
        "custody_path_presence": _strip_forbidden(route_context),
        "evidence_summaries": _strip_forbidden(evidence_summaries),
        "disclaimer": "Investigative lead only. Verification required.",
    }
    _reject_forbidden_recursive(packet)
    return packet


def format_metric(value: Any, display_format: str = "Decimal") -> str:
    """Format metric values for cards and labels."""
    numeric = _to_float(value)
    if numeric is None:
        return "Unavailable"
    if display_format == "Percentage":
        return f"{numeric * 100:.2f}%"
    return f"{numeric:.4f}"


def source_data_empty(df: pd.DataFrame) -> bool:
    """Return whether no source-lead records are available."""
    return df.empty


def build_profile_weights_df(selected_profile: dict[str, Any]) -> pd.DataFrame:
    """Build selected scoring-profile weights for display."""
    rows = []
    for key in ["embedding_similarity", "actor_risk", "violation_signal", "path_proximity", "on_path"]:
        value = _to_float(selected_profile.get(key))
        if value is not None:
            rows.append({"component": _component_label(key), "weight": value})
    return pd.DataFrame(rows, columns=["component", "weight"])


def build_validation_profile_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize validation-profile comparison rows."""
    if df.empty:
        return pd.DataFrame()
    validate_validation_profiles(df)
    prepared = df.copy()
    for column in ["candidate_coverage", "top1_accuracy", "top3_accuracy", "top5_accuracy", "mrr"]:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    prepared["selected"] = prepared["selected"].map(normalize_on_path)
    return prepared


def build_research_insights(summary: dict[str, Any]) -> list[str]:
    """Generate deterministic aggregate research interpretation cards."""
    metrics = extract_test_metrics(summary)
    random_metrics = extract_random_metrics(summary)
    insights: list[str] = []
    top3 = metrics.get("top3_accuracy")
    mrr = metrics.get("mean_reciprocal_rank")
    random_mrr = random_metrics.get("mean_reciprocal_rank")
    evaluated = metrics.get("evaluated_batch_count")
    if top3 is not None:
        insights.append(f"The source appeared within the top three candidates for {top3 * 100:.1f}% of evaluated test batches.")
    if mrr is not None and random_mrr is not None:
        insights.append(f"The selected localizer achieved an MRR of {mrr:.4f} compared with an expected random MRR of {random_mrr:.4f}.")
    if evaluated is not None:
        insights.append(f"The test evaluation contains {int(evaluated)} counterfeit batches and therefore requires multi-seed confirmation.")
    insights.append("Candidate rankings are not causal proof and require regulatory follow-up.")
    return insights


def render_source_localization(data: dict[str, Any]) -> None:
    """Render the Source Localization Intelligence dashboard page."""
    import streamlit as st

    _render_header()
    for error in data.get("errors", []):
        st.warning(f"{error['relative_path']}: {error['error_message']}")

    summary = data.get("localization", {})
    operations = data.get("operations", {})
    source_raw = operations.get("source_suspects", pd.DataFrame())
    validation_raw = operations.get("validation_profiles", pd.DataFrame())
    events_df = operations.get("events", pd.DataFrame())
    nodes_df = operations.get("nodes", pd.DataFrame())

    missing_sections = validate_localization_summary(summary)
    if missing_sections:
        st.warning(f"Localization summary is missing section(s): {', '.join(missing_sections)}")

    try:
        if isinstance(source_raw, pd.DataFrame) and not source_raw.empty:
            source_df = prepare_source_suspects(source_raw)
        else:
            source_df = pd.DataFrame()
        if isinstance(nodes_df, pd.DataFrame):
            check_forbidden_columns(nodes_df, "nodes")
        if isinstance(events_df, pd.DataFrame):
            check_forbidden_columns(events_df, "events")
        validation_df = build_validation_profile_df(validation_raw) if isinstance(validation_raw, pd.DataFrame) else pd.DataFrame()
    except ValueError as exc:
        st.error(str(exc))
        return

    tabs = st.tabs(["Performance Overview", "Operational Lead Explorer", "Candidate Evidence Analysis"])
    with tabs[0]:
        _render_performance_tab(st, summary, validation_df)
    with tabs[1]:
        filtered = _render_operational_tab(st, source_df)
    with tabs[2]:
        _render_candidate_tab(st, filtered if "filtered" in locals() else source_df, events_df, nodes_df)


def _render_header() -> None:
    from dashboard.components.layout import render_page_header

    render_page_header(
        eyebrow="COUNTERFEIT SOURCE INTELLIGENCE",
        title="Source Localization",
        description=(
            "Graph-based ranking of plausible pharmaceutical supply-chain source candidates "
            "for evidence-driven investigation."
        ),
        badges=["Candidate Ranking", "Graph Embeddings", "Custody Evidence", "Validation Selected"],
        notice=(
            "Source-localization rankings are investigative leads and must be verified through "
            "physical inspection, custody audits, and regulatory investigation."
        ),
    )


def _render_performance_tab(st: Any, summary: dict[str, Any], validation_df: pd.DataFrame) -> None:
    display_format = st.radio("Metric display format", ["Decimal", "Percentage"], horizontal=True, key="source_metric_display")
    profile = summary.get("selected_profile", {}) if isinstance(summary.get("selected_profile"), dict) else {}
    st.markdown('<div class="pg-section-title">Selected Profile Summary</div>', unsafe_allow_html=True)
    profile_name = _clean_scalar(profile.get("name") or "Unavailable")
    _render_card(st, "Selected profile", profile_name, "Selected using validation data and frozen before test evaluation.")
    weight_df = build_profile_weights_df(profile)
    fig = _profile_weight_figure(weight_df)
    if fig is None:
        st.dataframe(weight_df, hide_index=True, width="stretch")
    else:
        st.plotly_chart(fig, width="stretch")
    st.caption("The scoring profile was selected using validation data and frozen before test evaluation.")

    st.markdown('<div class="pg-section-title">Test Performance KPIs</div>', unsafe_allow_html=True)
    metrics = extract_test_metrics(summary)
    cards = [
        ("Candidate coverage", format_metric(metrics["candidate_coverage"], display_format), "True source included in candidate set."),
        ("Top-1 accuracy", format_metric(metrics["top1_accuracy"], display_format), "Source candidate ranked first."),
        ("Top-3 accuracy", format_metric(metrics["top3_accuracy"], display_format), "Source candidate in top three."),
        ("Top-5 accuracy", format_metric(metrics["top5_accuracy"], display_format), "Source candidate in top five."),
        ("MRR", format_metric(metrics["mean_reciprocal_rank"], display_format), "Mean reciprocal rank."),
        ("Average candidate count", format_metric(metrics["mean_candidate_count"], "Decimal"), "Mean candidates per evaluated batch."),
    ]
    _render_card_rows(cards, 3)

    st.markdown('<div class="pg-section-title">Proposed Method Versus Expected Random</div>', unsafe_allow_html=True)
    comparison_df = build_proposed_vs_random_df(summary)
    fig = _proposed_vs_random_figure(comparison_df)
    if fig is None:
        st.info("Proposed-versus-random chart is unavailable.")
    else:
        st.plotly_chart(fig, width="stretch")

    improvements = extract_improvement_metrics(summary)
    improvement_cards = [
        ("Top-1 improvement", format_metric(improvements["top1_accuracy"], display_format), "Absolute difference over expected random."),
        ("Top-3 improvement", format_metric(improvements["top3_accuracy"], display_format), "Absolute difference over expected random."),
        ("Top-5 improvement", format_metric(improvements["top5_accuracy"], display_format), "Absolute difference over expected random."),
        ("MRR improvement", format_metric(improvements["mean_reciprocal_rank"], display_format), "Absolute difference over expected random."),
    ]
    _render_card_rows(improvement_cards, 4)

    st.markdown('<div class="pg-section-title">Validation Profile Comparison</div>', unsafe_allow_html=True)
    if validation_df.empty:
        st.warning("Validation profile comparison artifact is unavailable.")
    else:
        fig = _validation_profile_figure(validation_df)
        if fig is None:
            st.info("Validation profile chart is unavailable.")
        else:
            st.plotly_chart(fig, width="stretch")
        st.dataframe(_format_validation_table(validation_df), hide_index=True, width="stretch")

    st.markdown('<div class="pg-section-title">Research Interpretation</div>', unsafe_allow_html=True)
    _render_card_rows([("Evidence-based interpretation", "", insight) for insight in build_research_insights(summary)], 2)
    limitations = [
        "Synthetic benchmark.",
        "One prototype seed.",
        "Limited counterfeit test support.",
        "Candidate ranking is not causal proof.",
        "Bayesian source baseline deferred to paper phase.",
    ]
    st.markdown(
        '<div class="pg-disclaimer"><strong>Limitations</strong><ul style="margin:0.55rem 0 0 1.1rem;">'
        + "".join(f"<li>{escape(item)}</li>" for item in limitations)
        + "</ul></div>",
        unsafe_allow_html=True,
    )


def _render_operational_tab(st: Any, source_df: pd.DataFrame) -> pd.DataFrame:
    st.markdown('<div class="pg-section-title">Operational Filters</div>', unsafe_allow_html=True)
    if source_df.empty:
        st.info("No operational source-suspect records are available.")
        return pd.DataFrame()
    _ensure_filter_defaults(st, source_df)
    roles = sorted(source_df["suspect_role"].dropna().astype(str).unique().tolist())
    max_rank_available = int(source_df["rank"].max()) if not source_df.empty else 1
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        batch_search = st.text_input("Batch search", key="source_batch_search")
        node_search = st.text_input("Suspect node search", key="source_node_search")
    with col2:
        selected_roles = st.multiselect("Role filter", roles, key="source_role_filter")
        min_score = st.slider("Minimum suspect score", 0.0, 1.0, step=0.01, key="source_min_score")
    with col3:
        on_path_filter = st.selectbox(
            "On-path filter",
            ["All candidates", "On observed custody path", "Upstream/off-path candidates"],
            key="source_on_path_filter",
        )
        max_rank = st.slider("Maximum rank", 1, max_rank_available, key="source_max_rank")
    with col4:
        top_n = st.selectbox("Top-N nodes", [10, 20, 30, 50], key="source_top_n")
        st.write("")
        if st.button("Reset filters", key="source_reset_filters"):
            st.session_state["source_batch_search"] = ""
            st.session_state["source_node_search"] = ""
            st.session_state["source_role_filter"] = roles
            st.session_state["source_min_score"] = 0.0
            st.session_state["source_on_path_filter"] = "All candidates"
            st.session_state["source_max_rank"] = max_rank_available
            st.session_state["source_top_n"] = 20
            st.rerun()

    filtered = filter_source_leads(source_df, batch_search, node_search, selected_roles, min_score, on_path_filter, max_rank)
    if filtered.empty:
        st.info("No source-lead candidates match the current filters.")
        return filtered

    kpis = _operational_kpis(filtered)
    _render_card_rows(
        [
            ("Candidate records", str(kpis["candidate_records"]), "Filtered operational rows."),
            ("Unique flagged batches", str(kpis["unique_batches"]), "Distinct batches represented."),
            ("Unique suspect nodes", str(kpis["unique_nodes"]), "Distinct candidate nodes."),
            ("Mean suspect score", format_metric(kpis["mean_score"]), "Average suspect score."),
            ("On-path candidate share", format_metric(kpis["on_path_share"], "Percentage"), "Share observed on custody path."),
            ("Highest candidate score", format_metric(kpis["max_score"]), "Maximum suspect score."),
        ],
        3,
    )

    node_df = aggregate_nodes(filtered)
    role_df = aggregate_roles(filtered)
    st.markdown('<div class="pg-section-title">Most Recurrent Suspect Nodes</div>', unsafe_allow_html=True)
    metric_label = st.selectbox(
        "Node chart metric",
        ["Linked batches", "Mean suspect score", "Maximum suspect score", "On-path share", "Best rank"],
        key="source_node_metric",
    )
    fig = _node_aggregation_figure(node_df, metric_label, int(top_n))
    if fig is None:
        st.info("Recurrent node chart is unavailable.")
    else:
        st.plotly_chart(fig, width="stretch")

    st.markdown('<div class="pg-section-title">Role Composition</div>', unsafe_allow_html=True)
    role_metric = st.selectbox(
        "Role chart metric",
        ["Candidate records", "Unique candidate nodes", "Average suspect score"],
        key="source_role_metric",
    )
    fig = _role_figure(role_df, role_metric)
    if fig is None:
        st.info("Role composition chart is unavailable.")
    else:
        st.plotly_chart(fig, width="stretch")

    st.markdown('<div class="pg-section-title">Score Versus Recurrence Map</div>', unsafe_allow_html=True)
    fig = _score_recurrence_figure(node_df)
    if fig is None:
        st.info("Score-versus-recurrence map is unavailable.")
    else:
        st.plotly_chart(fig, width="stretch")

    st.markdown('<div class="pg-section-title">Operational Candidate Table</div>', unsafe_allow_html=True)
    display = _format_source_table(filtered)
    st.dataframe(display, hide_index=True, width="stretch")
    export_df = safe_export_source_leads(filtered)
    st.download_button(
        "Download Filtered Source Leads",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_source_leads.csv",
        mime="text/csv",
        disabled=export_df.empty,
    )
    return filtered


def _render_candidate_tab(st: Any, filtered_df: pd.DataFrame, events_df: pd.DataFrame, nodes_df: pd.DataFrame) -> None:
    st.markdown('<div class="pg-section-title">Candidate Evidence Analysis</div>', unsafe_allow_html=True)
    if filtered_df.empty:
        st.info("No filtered suspect nodes are available for candidate evidence analysis.")
        return
    node_df = aggregate_nodes(filtered_df)
    default_node = select_default_node(node_df)
    if default_node is None:
        st.info("No suspect node can be selected.")
        return
    options = node_df["suspect_node_id"].tolist()
    if st.session_state.get("source_selected_node") not in options:
        st.session_state["source_selected_node"] = default_node
    labels = {
        row["suspect_node_id"]: (
            f"{row['suspect_node_id']} | {row['primary_suspect_role']} | "
            f"{int(row['linked_batches'])} linked batches | mean score {row['mean_suspect_score']:.4f}"
        )
        for _, row in node_df.iterrows()
    }
    selected_node = st.selectbox(
        "Suspect node",
        options,
        index=options.index(st.session_state["source_selected_node"]),
        format_func=lambda value: labels.get(value, value),
        key="source_selected_node_widget",
    )
    st.session_state["source_selected_node"] = selected_node
    selected_aggregate = node_df[node_df["suspect_node_id"] == selected_node].iloc[0].to_dict()
    linked = sort_linked_batches(filtered_df, selected_node)
    _render_node_command_bar(st, selected_aggregate)

    component_summary = summarize_candidate_components(linked)
    fig = _component_summary_figure(component_summary)
    if fig is None:
        st.dataframe(component_summary, hide_index=True, width="stretch")
    else:
        st.plotly_chart(fig, width="stretch")
    st.caption("These components explain ranking inputs and do not establish causal responsibility.")

    batch_options = linked["batch_id"].astype(str).tolist()
    if st.session_state.get("source_linked_batch") not in batch_options:
        st.session_state["source_linked_batch"] = batch_options[0]
    selected_batch = st.selectbox("Linked batch", batch_options, key="source_linked_batch")
    selected_record = linked[linked["batch_id"].astype(str) == selected_batch].iloc[0]
    _render_selected_record(st, selected_record)
    fig = _rank_position_figure(linked)
    if fig is not None:
        st.plotly_chart(fig, width="stretch")

    route = extract_custody_route(events_df, selected_batch)
    route_position = detect_node_route_position(route, selected_node)
    _render_route_context(st, selected_batch, selected_node, route, route_position)
    metadata = _node_metadata(nodes_df, selected_node)
    st.markdown('<div class="pg-section-title">Node Metadata</div>', unsafe_allow_html=True)
    if metadata:
        _render_key_value_grid(st, metadata)
    else:
        st.info("Node metadata is unavailable for the selected candidate.")

    summaries = collect_unique_evidence_summaries(linked)
    st.markdown('<div class="pg-section-title">Evidence Summary Collection</div>', unsafe_allow_html=True)
    _render_summary_groups(st, summaries)

    packet = build_node_packet(
        selected_node,
        metadata,
        selected_aggregate,
        linked,
        component_summary,
        {"selected_batch": selected_batch, "route": route, **route_position},
        summaries,
    )
    st.download_button(
        "Download selected-node investigation packet",
        data=json.dumps(packet, indent=2, sort_keys=True, default=str).encode("utf-8"),
        file_name=f"{selected_node}_source_lead_packet.json",
        mime="application/json",
    )


def _profile_weight_figure(weight_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or weight_df.empty:
        return None
    fig = px.bar(weight_df, x="weight", y="component", orientation="h", labels={"weight": "Weight", "component": ""})
    fig.update_traces(marker_color="#2dd4bf", hovertemplate="%{y}: %{x:.4f}<extra></extra>")
    fig.update_layout(xaxis={"range": [0, 1]})
    _style_figure(fig, "Selected Profile Weights", x_title="Weight")
    return fig


def _proposed_vs_random_figure(comparison_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or comparison_df.empty:
        return None
    fig = px.bar(
        comparison_df,
        x="metric",
        y="value",
        color="method",
        barmode="group",
        hover_data={"value": ":.4f", "absolute_improvement": ":.4f"},
        labels={"metric": "Metric", "value": "Value", "method": "Method", "absolute_improvement": "Absolute improvement"},
    )
    fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, "Proposed Localizer vs Expected Random", y_title="Score")
    return fig


def _validation_profile_figure(validation_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or validation_df.empty:
        return None
    long_df = validation_df.melt(
        id_vars=["profile", "selected"],
        value_vars=["top1_accuracy", "top3_accuracy", "top5_accuracy", "mrr"],
        var_name="metric",
        value_name="value",
    )
    long_df["metric"] = long_df["metric"].map(
        {"top1_accuracy": "Top-1", "top3_accuracy": "Top-3", "top5_accuracy": "Top-5", "mrr": "MRR"}
    )
    fig = px.bar(
        long_df,
        x="metric",
        y="value",
        color="profile",
        barmode="group",
        hover_data={"value": ":.4f", "selected": True},
        labels={"metric": "Metric", "value": "Validation score", "profile": "Profile"},
    )
    fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, "Validation Profile Comparison", y_title="Score")
    return fig


def _node_aggregation_figure(node_df: pd.DataFrame, metric_label: str, top_n: int) -> Any:
    if not PLOTLY_AVAILABLE or node_df.empty:
        return None
    metric_map = {
        "Linked batches": "linked_batches",
        "Mean suspect score": "mean_suspect_score",
        "Maximum suspect score": "maximum_suspect_score",
        "On-path share": "on_path_share",
        "Best rank": "minimum_rank",
    }
    metric = metric_map[metric_label]
    ascending = metric_label == "Best rank"
    chart_df = node_df.sort_values([metric, "suspect_node_id"], ascending=[ascending, True]).head(top_n)
    fig = px.bar(
        chart_df,
        x=metric,
        y="suspect_node_id",
        orientation="h",
        color="primary_suspect_role",
        hover_data={
            "linked_batches": True,
            "mean_suspect_score": ":.4f",
            "maximum_suspect_score": ":.4f",
            "minimum_rank": True,
            "on_path_share": ":.2%",
        },
        labels={metric: metric_label, "suspect_node_id": "Suspect node", "primary_suspect_role": "Role"},
    )
    fig.update_layout(yaxis={"autorange": "reversed"})
    _style_figure(fig, f"Most Recurrent Suspect Nodes by {metric_label}", x_title=metric_label)
    return fig


def _role_figure(role_df: pd.DataFrame, metric_label: str) -> Any:
    if not PLOTLY_AVAILABLE or role_df.empty:
        return None
    metric_map = {
        "Candidate records": "candidate_records",
        "Unique candidate nodes": "unique_candidate_nodes",
        "Average suspect score": "average_suspect_score",
    }
    metric = metric_map[metric_label]
    fig = px.bar(
        role_df.sort_values(metric, ascending=False),
        x="suspect_role",
        y=metric,
        labels={"suspect_role": "Role", metric: metric_label},
        hover_data={metric: ":.4f" if "score" in metric else True},
    )
    fig.update_traces(marker_color="#2dd4bf")
    _style_figure(fig, "Role Composition", y_title=metric_label)
    return fig


def _score_recurrence_figure(node_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or node_df.empty:
        return None
    fig = px.scatter(
        node_df,
        x="linked_batches",
        y="mean_suspect_score",
        size="maximum_suspect_score",
        color="primary_suspect_role",
        text="suspect_node_id",
        hover_data={
            "suspect_node_id": True,
            "linked_batches": True,
            "mean_suspect_score": ":.4f",
            "maximum_suspect_score": ":.4f",
            "minimum_rank": True,
            "on_path_share": ":.2%",
        },
        labels={"linked_batches": "Linked batches", "mean_suspect_score": "Mean suspect score", "primary_suspect_role": "Role"},
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, "Score Versus Recurrence Map", x_title="Linked batches", y_title="Mean suspect score")
    return fig


def _component_summary_figure(component_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or component_df.empty:
        return None
    fig = px.bar(
        component_df,
        x="component",
        y="value",
        color="statistic",
        barmode="group",
        labels={"component": "Component", "value": "Value", "statistic": "Statistic"},
        hover_data={"value": ":.4f"},
    )
    fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, "Operational Ranking Components", y_title="Value")
    return fig


def _rank_position_figure(linked_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or linked_df.empty:
        return None
    fig = px.bar(
        linked_df,
        x="batch_id",
        y="rank",
        color="on_path",
        hover_data={"rank": True, "suspect_score": ":.4f", "on_path": True},
        labels={"batch_id": "Batch", "rank": "Candidate rank", "on_path": "On path"},
    )
    fig.update_layout(yaxis={"autorange": "reversed"})
    _style_figure(fig, "Selected Node Rank Across Linked Batches", y_title="Rank")
    return fig


def _route_figure(route: list[str], selected_node: str) -> Any:
    if not PLOTLY_AVAILABLE or not route:
        return None
    route_df = pd.DataFrame({"node_id": route, "position": range(1, len(route) + 1), "y": [0] * len(route)})
    route_df["selected"] = route_df["node_id"] == selected_node
    fig = go.Figure(
        data=[
            go.Scatter(
                x=route_df["position"],
                y=route_df["y"],
                mode="lines+markers+text",
                text=route_df["node_id"],
                textposition="top center",
                marker={
                    "size": [18 if value else 13 for value in route_df["selected"]],
                    "color": ["#f59e0b" if value else "#2dd4bf" for value in route_df["selected"]],
                },
                line={"color": "#38bdf8", "width": 2},
                hovertemplate="Node: %{text}<br>Route position: %{x}<extra></extra>",
            )
        ]
    )
    fig.update_yaxes(visible=False)
    fig.update_xaxes(visible=False)
    _style_figure(fig, "Custody-Path Context")
    return fig


def _operational_kpis(filtered: pd.DataFrame) -> dict[str, Any]:
    return {
        "candidate_records": int(len(filtered)),
        "unique_batches": int(filtered["batch_id"].nunique()),
        "unique_nodes": int(filtered["suspect_node_id"].nunique()),
        "mean_score": float(filtered["suspect_score"].mean()) if not filtered.empty else None,
        "on_path_share": float(filtered["on_path"].mean()) if not filtered.empty else None,
        "max_score": float(filtered["suspect_score"].max()) if not filtered.empty else None,
    }


def _format_validation_table(validation_df: pd.DataFrame) -> pd.DataFrame:
    display = validation_df.copy()
    display["selected"] = display["selected"].map(lambda value: "Yes" if normalize_on_path(value) else "No")
    return display.rename(
        columns={
            "profile": "Profile",
            "candidate_coverage": "Candidate Coverage",
            "top1_accuracy": "Top-1",
            "top3_accuracy": "Top-3",
            "top5_accuracy": "Top-5",
            "mrr": "MRR",
            "selected": "Selected",
        }
    )


def _format_source_table(source_df: pd.DataFrame) -> pd.DataFrame:
    columns = {
        "batch_id": "Batch ID",
        "batch_risk_score": "Batch Risk Score",
        "rank": "Rank",
        "suspect_node_id": "Suspect Node",
        "suspect_role": "Suspect Role",
        "suspect_score": "Suspect Score",
        "on_path": "On Path",
        "embedding_similarity": "Embedding Similarity",
        "actor_risk": "Actor Risk",
        "violation_signal": "Violation Signal",
        "path_proximity": "Path Proximity",
        "evidence_summary": "Evidence Summary",
    }
    existing = [column for column in columns if column in source_df.columns]
    display = source_df[existing].copy().rename(columns=columns)
    for column in ["Batch Risk Score", "Suspect Score", "Embedding Similarity", "Actor Risk", "Violation Signal", "Path Proximity"]:
        if column in display.columns:
            display[column] = pd.to_numeric(display[column], errors="coerce").map(format_metric)
    if "On Path" in display.columns:
        display["On Path"] = display["On Path"].map(lambda value: "Yes" if normalize_on_path(value) else "No")
    return display.map(_clean_scalar)


def _render_node_command_bar(st: Any, row: dict[str, Any]) -> None:
    cards = [
        ("Suspect node ID", _clean_scalar(row.get("suspect_node_id")), "Investigative lead — verification required."),
        ("Role", _clean_scalar(row.get("primary_suspect_role")), "Primary operational role."),
        ("Linked batches", str(int(row.get("linked_batches", 0))), "Distinct batches linked after filters."),
        ("Mean suspect score", format_metric(row.get("mean_suspect_score")), "Average score."),
        ("Maximum score", format_metric(row.get("maximum_suspect_score")), "Highest score."),
        ("Best rank", str(int(row.get("minimum_rank", 0))), "Lower rank is better."),
        ("On-path share", format_metric(row.get("on_path_share"), "Percentage"), "Share observed on custody paths."),
    ]
    _render_card_rows(cards, 4)


def _render_selected_record(st: Any, row: pd.Series) -> None:
    fields = [
        ("Batch ID", row.get("batch_id")),
        ("Batch risk score", format_metric(row.get("batch_risk_score"))),
        ("Candidate rank", row.get("rank")),
        ("Suspect score", format_metric(row.get("suspect_score"))),
        ("On-path status", "Yes" if normalize_on_path(row.get("on_path")) else "No"),
        ("Embedding similarity", format_metric(row.get("embedding_similarity"))),
        ("Actor risk", format_metric(row.get("actor_risk"))),
        ("Violation signal", format_metric(row.get("violation_signal"))),
        ("Path proximity", format_metric(row.get("path_proximity"))),
        ("Evidence summary", row.get("evidence_summary")),
    ]
    _render_key_value_grid(st, {key: _clean_scalar(value) for key, value in fields if _clean_scalar(value)})


def _render_route_context(st: Any, batch_id: str, node_id: str, route: list[str], route_position: dict[str, Any]) -> None:
    st.markdown('<div class="pg-section-title">Custody-Path Context</div>', unsafe_allow_html=True)
    if not route:
        st.info("Custody events are unavailable for the selected linked batch.")
        return
    status = "appears on the observed route" if route_position["on_route"] else "does not appear on the observed route"
    index_text = f" First route position: {route_position['first_index']}." if route_position["first_index"] else ""
    _render_card(st, "Route context", "", f"For batch {batch_id}, node {node_id} {status}.{index_text} Route presence is not proof of wrongdoing.")
    fig = _route_figure(route, node_id)
    if fig is None:
        st.write(" → ".join(route))
    else:
        st.plotly_chart(fig, width="stretch")


def _node_metadata(nodes_df: pd.DataFrame, node_id: str) -> dict[str, Any]:
    if nodes_df.empty or "node_id" not in nodes_df.columns:
        return {}
    check_forbidden_columns(nodes_df, "nodes")
    row_df = nodes_df[nodes_df["node_id"].astype(str) == str(node_id)]
    if row_df.empty:
        return {}
    row = row_df.iloc[0].to_dict()
    return {column.replace("_", " ").title(): _clean_scalar(row.get(column)) for column in NODE_METADATA_COLUMNS if column in row and _clean_scalar(row.get(column))}


def _render_summary_groups(st: Any, summaries: dict[str, list[str]]) -> None:
    labels = {"on_path": "On observed custody path", "off_path": "Upstream/off-path"}
    for key, label in labels.items():
        entries = summaries.get(key, [])
        with st.expander(f"{label} summaries ({len(entries)})"):
            if not entries:
                st.info("No unique evidence summaries in this group.")
            for entry in entries:
                st.markdown(f"- {escape(entry)}")


def _ensure_filter_defaults(st: Any, source_df: pd.DataFrame) -> None:
    roles = sorted(source_df["suspect_role"].dropna().astype(str).unique().tolist())
    max_rank = int(source_df["rank"].max()) if not source_df.empty else 1
    st.session_state.setdefault("source_batch_search", "")
    st.session_state.setdefault("source_node_search", "")
    st.session_state.setdefault("source_role_filter", roles)
    st.session_state.setdefault("source_min_score", 0.0)
    st.session_state.setdefault("source_on_path_filter", "All candidates")
    st.session_state.setdefault("source_max_rank", max_rank)
    st.session_state.setdefault("source_top_n", 20)
    if st.session_state["source_max_rank"] > max_rank:
        st.session_state["source_max_rank"] = max_rank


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


def _render_key_value_grid(st: Any, values: dict[str, Any]) -> None:
    cards = [(str(key), str(value), "") for key, value in values.items()]
    _render_card_rows(cards, 3)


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


def _component_label(column: str) -> str:
    return {
        "embedding_similarity": "Embedding similarity",
        "actor_risk": "Actor risk",
        "violation_signal": "Violation signal",
        "path_proximity": "Path proximity",
        "on_path": "On path",
    }.get(column, column.replace("_", " ").title())


def _strip_forbidden(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip_forbidden(item) for key, item in value.items() if key not in FORBIDDEN_COLUMNS}
    if isinstance(value, list):
        return [_strip_forbidden(item) for item in value]
    if _is_missing(value):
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


def _to_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(numeric):
        return None
    return numeric


def _clean_scalar(value: Any) -> str:
    if _is_missing(value):
        return ""
    return str(value)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
