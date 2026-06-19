"""Interactive Executive Overview page for the local dashboard."""

from __future__ import annotations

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


MODEL_ORDER = ["Rules Only", "Random Forest", "LightGBM", "GraphSAGE"]
MODEL_METRICS = {
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "pr_auc": "PR-AUC",
}
INTERCEPTION_STRATEGY_ORDER = ["GraphSAGE", "LightGBM", "FIFO", "Random Expected"]
LOCALIZATION_METRICS = {
    "top1_accuracy": "Top-1",
    "top3_accuracy": "Top-3",
    "top5_accuracy": "Top-5",
    "mean_reciprocal_rank": "MRR",
}


def format_metric(value: Any, display_format: str = "Decimal") -> str:
    """Format a dashboard metric without inventing missing values."""
    numeric = _to_float(value)
    if numeric is None:
        return "Unavailable"
    if display_format == "Percentage":
        return f"{numeric * 100:.2f}%"
    return f"{numeric:.4f}"


def extract_kpis(data: dict[str, Any], display_format: str = "Decimal") -> list[dict[str, Any]]:
    """Extract the six Executive Overview KPI cards from loaded artifacts."""
    graphsage_metrics = data.get("graphsage", {}).get("test_metrics", {})
    comparison_summary = data.get("comparison", {}).get("summary", {})
    localization_metrics = data.get("localization", {}).get("test_metrics", {})
    genai_metrics = data.get("genai", {}).get("aggregate_metrics", {})

    strongest_baseline_delta = _extract_graphsage_baseline_delta(comparison_summary)
    interception_at_5 = _extract_graphsage_interception_at_5(data)
    consistency = (
        genai_metrics.get("micro_factual_consistency_rate")
        if "micro_factual_consistency_rate" in genai_metrics
        else genai_metrics.get("macro_factual_consistency_rate")
    )

    kpis = [
        {
            "title": "GraphSAGE test F1",
            "value": graphsage_metrics.get("f1"),
            "subtitle": "Counterfeit class performance on frozen test split.",
        },
        {
            "title": "GraphSAGE test recall",
            "value": graphsage_metrics.get("recall"),
            "subtitle": "Share of counterfeit test batches detected.",
        },
        {
            "title": "Improvement over strongest baseline",
            "value": strongest_baseline_delta,
            "subtitle": "Absolute F1 gain over the best non-GNN baseline.",
        },
        {
            "title": "Source-localization Top-1",
            "value": localization_metrics.get("top1_accuracy"),
            "subtitle": "True source ranked first for counterfeit test batches.",
        },
        {
            "title": "Interception at 5% budget",
            "value": interception_at_5,
            "subtitle": "Counterfeits intercepted by GraphSAGE top-k inspection.",
        },
        {
            "title": "GenAI factual consistency",
            "value": consistency,
            "subtitle": "Real report factual consistency against evidence packs.",
        },
    ]
    for item in kpis:
        item["display_value"] = format_metric(item["value"], display_format)
    return kpis


def build_model_comparison_dataframe(data: dict[str, Any]) -> pd.DataFrame:
    """Build a long-form model comparison table for Plotly."""
    table = data.get("comparison", {}).get("table", pd.DataFrame())
    if not isinstance(table, pd.DataFrame) or table.empty or "model" not in table.columns:
        return pd.DataFrame(columns=["model", "metric", "score"])

    available_metrics = [metric for metric in MODEL_METRICS if metric in table.columns]
    if not available_metrics:
        return pd.DataFrame(columns=["model", "metric", "score"])

    filtered = table[table["model"].isin(MODEL_ORDER)].copy()
    if filtered.empty:
        return pd.DataFrame(columns=["model", "metric", "score"])

    filtered["model"] = pd.Categorical(filtered["model"], categories=MODEL_ORDER, ordered=True)
    filtered = filtered.sort_values("model")
    long_df = filtered.melt(
        id_vars=["model"],
        value_vars=available_metrics,
        var_name="metric_key",
        value_name="score",
    )
    long_df["metric"] = long_df["metric_key"].map(MODEL_METRICS)
    long_df["score"] = pd.to_numeric(long_df["score"], errors="coerce")
    long_df = long_df.dropna(subset=["score"])
    long_df["score"] = long_df["score"].clip(0, 1)
    return long_df[["model", "metric", "score"]].reset_index(drop=True)


def build_model_table(data: dict[str, Any]) -> pd.DataFrame:
    """Return a compact model-comparison table for display."""
    table = data.get("comparison", {}).get("table", pd.DataFrame())
    columns = ["model", "precision", "recall", "f1", "pr_auc"]
    if not isinstance(table, pd.DataFrame) or table.empty or "model" not in table.columns:
        return pd.DataFrame(columns=["Model", "Precision", "Recall", "F1", "PR-AUC"])
    existing_columns = [column for column in columns if column in table.columns]
    compact = table[table["model"].isin(MODEL_ORDER)][existing_columns].copy()
    compact["model"] = pd.Categorical(compact["model"], categories=MODEL_ORDER, ordered=True)
    compact = compact.sort_values("model")
    rename_map = {"model": "Model", "precision": "Precision", "recall": "Recall", "f1": "F1", "pr_auc": "PR-AUC"}
    return compact.rename(columns=rename_map).reset_index(drop=True)


def prepare_inspection_curve(data: dict[str, Any], include_baselines: bool = True) -> pd.DataFrame:
    """Prepare the inspection interception curve for charting."""
    curve = data.get("optimization", {}).get("interception_curve", pd.DataFrame())
    required = {"strategy", "budget_percentage", "interception_rate"}
    if not isinstance(curve, pd.DataFrame) or curve.empty or not required.issubset(curve.columns):
        return pd.DataFrame(columns=["strategy", "budget_percentage", "interception_rate"])
    prepared = curve.loc[:, ["strategy", "budget_percentage", "interception_rate"]].copy()
    prepared["budget_percentage"] = pd.to_numeric(prepared["budget_percentage"], errors="coerce")
    prepared["interception_rate"] = pd.to_numeric(prepared["interception_rate"], errors="coerce").clip(0, 1)
    prepared = prepared.dropna(subset=["budget_percentage", "interception_rate"])
    if not include_baselines:
        prepared = prepared[prepared["strategy"] == "GraphSAGE"]
    prepared["strategy"] = pd.Categorical(
        prepared["strategy"],
        categories=INTERCEPTION_STRATEGY_ORDER,
        ordered=True,
    )
    return prepared.sort_values(["budget_percentage", "strategy"]).reset_index(drop=True)


def prepare_localization_metrics(data: dict[str, Any]) -> pd.DataFrame:
    """Prepare proposed and expected-random localization metrics."""
    localization = data.get("localization", {})
    test_metrics = localization.get("test_metrics", {})
    random_metrics = localization.get("random_expected_baseline", {})
    rows: list[dict[str, Any]] = []

    for key, label in LOCALIZATION_METRICS.items():
        value = _to_float(test_metrics.get(key))
        if value is not None:
            rows.append({"method": "Proposed Localizer", "metric": label, "score": value})

    random_key_map = {
        "top1_accuracy": "random_top1_accuracy",
        "top3_accuracy": "random_top3_accuracy",
        "top5_accuracy": "random_top5_accuracy",
        "mean_reciprocal_rank": "random_mrr",
    }
    for key, label in LOCALIZATION_METRICS.items():
        value = _to_float(random_metrics.get(random_key_map[key]))
        if value is not None:
            rows.append({"method": "Expected Random Ranking", "metric": label, "score": value})

    return pd.DataFrame(rows, columns=["method", "metric", "score"])


def calculate_pipeline_status(data: dict[str, Any]) -> list[dict[str, str]]:
    """Calculate dashboard pipeline stage readiness from artifact availability."""
    artifact_lookup = {record["relative_path"]: bool(record["exists"]) for record in data.get("artifacts", [])}
    stages = [
        ("Synthetic Generator", ["data/graph_metadata.json"]),
        ("Ledger", ["data/graph_metadata.json"]),
        ("Graph Builder", ["data/graph_metadata.json"]),
        ("Baselines", ["results/baselines.json"]),
        ("GraphSAGE", ["results/gnn_sage.json"]),
        ("Source Localization", ["results/localization.json"]),
        ("Inspection Optimizer", ["results/optimization.json"]),
        ("Grounded Reports", ["results/genai_generation.json"]),
        ("Consistency Checker", ["results/genai_eval.json"]),
    ]
    records: list[dict[str, str]] = []
    for stage, paths in stages:
        ready_count = sum(1 for path in paths if artifact_lookup.get(path, False))
        if ready_count == len(paths):
            status = "Ready"
        elif ready_count == 0:
            status = "Missing"
        else:
            status = "Partial"
        records.append({"stage": stage, "status": status})
    return records


def build_operational_findings(data: dict[str, Any]) -> list[str]:
    """Generate cautious findings from loaded optimization values only."""
    findings: list[str] = []
    strategies = data.get("optimization", {}).get("strategies", {})
    if isinstance(strategies, dict) and strategies:
        best_name = None
        best_auc = None
        for name, values in strategies.items():
            value = _to_float(values.get("normalized_interception_auc")) if isinstance(values, dict) else None
            if value is not None and (best_auc is None or value > best_auc):
                best_name = name
                best_auc = value
        if best_name is not None and best_auc is not None:
            findings.append(f"{best_name} has the highest loaded normalized interception AUC ({best_auc:.4f}).")

    improvement = data.get("optimization", {}).get("graphsage_improvement", {})
    random_delta = _to_float(improvement.get("interception_at_5_percent_minus_random")) if isinstance(improvement, dict) else None
    if random_delta is not None:
        findings.append(f"At a 5% inspection budget, GraphSAGE improves over expected random by {random_delta:.4f}.")
    return findings


def build_model_comparison_figure(model_df: pd.DataFrame, selected_models: list[str]) -> Any:
    """Create the grouped model performance chart."""
    if not PLOTLY_AVAILABLE:
        return None
    chart_df = model_df[model_df["model"].isin(selected_models)].copy()
    if chart_df.empty:
        return _empty_figure("Model comparison data unavailable")
    fig = px.bar(
        chart_df,
        x="metric",
        y="score",
        color="model",
        barmode="group",
        category_orders={"model": MODEL_ORDER, "metric": list(MODEL_METRICS.values())},
        labels={"metric": "Metric", "score": "Score", "model": "Model"},
        hover_data={"score": ":.4f"},
    )
    _style_score_figure(fig, "Frozen Model Performance")
    return fig


def build_interception_figure(curve_df: pd.DataFrame) -> Any:
    """Create the inspection interception curve chart."""
    if not PLOTLY_AVAILABLE:
        return None
    if curve_df.empty:
        return _empty_figure("Inspection curve data unavailable")
    fig = px.line(
        curve_df,
        x="budget_percentage",
        y="interception_rate",
        color="strategy",
        markers=True,
        category_orders={"strategy": INTERCEPTION_STRATEGY_ORDER},
        labels={
            "budget_percentage": "Inspection budget (%)",
            "interception_rate": "Counterfeit interception rate",
            "strategy": "Strategy",
        },
        hover_data={"interception_rate": ":.4f", "budget_percentage": ":.0f"},
    )
    _style_score_figure(fig, "Inspection Interception Curve")
    return fig


def build_localization_figure(localization_df: pd.DataFrame) -> Any:
    """Create the source-localization top-k chart."""
    if not PLOTLY_AVAILABLE:
        return None
    if localization_df.empty:
        return _empty_figure("Localization metrics unavailable")
    fig = px.bar(
        localization_df,
        x="metric",
        y="score",
        color="method",
        barmode="group",
        labels={"metric": "Metric", "score": "Score", "method": "Method"},
        hover_data={"score": ":.4f"},
    )
    _style_score_figure(fig, "Source Localization")
    return fig


def render_executive_overview(data: dict[str, Any]) -> None:
    """Render the complete artifact-driven Executive Overview page."""
    import streamlit as st

    errors = data.get("errors", [])
    _render_compact_hero()
    if errors:
        with st.expander("Artifact warnings", expanded=False):
            for error in errors:
                st.warning(f"{error['relative_path']}: {error['error_message']}")

    display_format = st.radio(
        "Metric display format",
        ["Decimal", "Percentage"],
        horizontal=True,
        key="executive_metric_display_format",
    )

    st.markdown('<div class="pg-section-title">Executive KPIs</div>', unsafe_allow_html=True)
    _render_kpi_cards(extract_kpis(data, display_format))

    st.markdown('<div class="pg-section-title">Model Performance</div>', unsafe_allow_html=True)
    model_df = build_model_comparison_dataframe(data)
    all_models = [model for model in MODEL_ORDER if model in set(model_df.get("model", []))]
    selected_models = st.multiselect(
        "Models shown",
        options=all_models,
        default=all_models,
        key="executive_model_filter",
    )
    if model_df.empty or not selected_models:
        st.warning("Model comparison artifact is unavailable or does not contain supported models.")
    else:
        figure = build_model_comparison_figure(model_df, selected_models)
        if figure is None:
            st.warning("Plotly is unavailable in the active Python environment.")
        else:
            st.plotly_chart(figure, width="stretch")
    model_table = build_model_table(data)
    if model_table.empty:
        st.info("Model comparison table is unavailable.")
    else:
        st.dataframe(model_table, hide_index=True, width="stretch")

    st.markdown('<div class="pg-section-title">Operational Value</div>', unsafe_allow_html=True)
    include_baselines = st.toggle("Show baseline strategies in inspection chart", value=True, key="executive_show_baselines")
    left, right = st.columns(2)
    with left:
        curve_df = prepare_inspection_curve(data, include_baselines=include_baselines)
        if curve_df.empty:
            st.warning("Inspection optimization curve is unavailable.")
        else:
            figure = build_interception_figure(curve_df)
            if figure is None:
                st.warning("Plotly is unavailable in the active Python environment.")
            else:
                st.plotly_chart(figure, width="stretch")
        for finding in build_operational_findings(data):
            st.caption(finding)
    with right:
        localization_df = prepare_localization_metrics(data)
        if localization_df.empty:
            st.warning("Source-localization metrics are unavailable.")
        else:
            figure = build_localization_figure(localization_df)
            if figure is None:
                st.warning("Plotly is unavailable in the active Python environment.")
            else:
                st.plotly_chart(figure, width="stretch")

    st.markdown('<div class="pg-section-title">Grounded Report Quality</div>', unsafe_allow_html=True)
    _render_genai_quality(data, display_format)

    st.markdown('<div class="pg-section-title">Pipeline Status</div>', unsafe_allow_html=True)
    _render_pipeline(calculate_pipeline_status(data))

    st.markdown('<div class="pg-section-title">Limitations</div>', unsafe_allow_html=True)
    _render_limitations()


def _render_compact_hero() -> None:
    from dashboard.components.layout import render_page_header

    render_page_header(
        eyebrow="AI-POWERED SUPPLY-CHAIN INTELLIGENCE",
        title="PharmaGraph Integrity",
        description=(
            "Artifact-driven overview of frozen GraphSAGE risk detection, source localization, "
            "inspection optimization, and grounded report consistency."
        ),
        badges=["GraphSAGE", "Synthetic benchmark", "Evidence-grounded reports", "CPU compatible", "Prototype"],
    )


def _render_kpi_cards(kpis: list[dict[str, Any]]) -> None:
    import streamlit as st

    rows = [kpis[:3], kpis[3:]]
    for row in rows:
        columns = st.columns(3)
        for column, item in zip(columns, row):
            with column:
                st.markdown(
                    f"""
<div class="pg-card">
  <div class="pg-card-title">{escape(str(item["title"]))}</div>
  <div class="pg-card-value">{escape(str(item["display_value"]))}</div>
  <div class="pg-card-caption">{escape(str(item["subtitle"]))}</div>
</div>
""",
                    unsafe_allow_html=True,
                )


def _render_genai_quality(data: dict[str, Any], display_format: str) -> None:
    import streamlit as st

    aggregate = data.get("genai", {}).get("aggregate_metrics", {})
    generation = data.get("genai", {}).get("generation", {})
    audit = data.get("genai", {}).get("eval", {}).get("controlled_corruption_audit", {})
    report_count = aggregate.get("report_count") or generation.get("report_count") or generation.get("generated_report_count")
    values = [
        ("Reports evaluated", report_count, "Count"),
        ("Factual claims", aggregate.get("total_factual_claim_count"), "Count"),
        ("Consistency", aggregate.get("micro_factual_consistency_rate"), display_format),
        ("Hallucination", aggregate.get("micro_hallucination_rate"), display_format),
        ("Citation coverage", aggregate.get("mean_citation_coverage_rate"), display_format),
        ("Corruption detection", audit.get("detection_rate"), display_format),
    ]
    columns = st.columns(3)
    for index, (label, value, mode) in enumerate(values):
        with columns[index % 3]:
            display = str(int(value)) if mode == "Count" and _to_float(value) is not None else format_metric(value, mode)
            st.markdown(
                f"""
<div class="pg-card">
  <div class="pg-card-title">{escape(label)}</div>
  <div class="pg-card-value">{escape(display)}</div>
</div>
""",
                unsafe_allow_html=True,
            )
    st.info(
        "Template-mode consistency validates the grounding pipeline; it does not prove that "
        "unrestricted LLM generation is hallucination-free."
    )
    st.caption("Primary real-report metrics are displayed separately from the controlled corruption audit.")


def _render_pipeline(stage_records: list[dict[str, str]]) -> None:
    import streamlit as st

    columns = st.columns(3)
    for index, record in enumerate(stage_records):
        status_class = "pg-status-ready" if record["status"] == "Ready" else "pg-status-missing"
        with columns[index % 3]:
            st.markdown(
                f"""
<div class="pg-card">
  <div class="pg-card-title">{escape(record["stage"])}</div>
  <span class="pg-status {status_class}">{escape(record["status"])}</span>
</div>
""",
                unsafe_allow_html=True,
            )


def _render_limitations() -> None:
    import streamlit as st

    limitations = [
        "Synthetic dataset.",
        "Single prototype seed.",
        "Small counterfeit test cohort.",
        "Multi-seed paper evaluation pending.",
        "Actual provider-generated LLM reports require separate evaluation.",
    ]
    items = "".join(f"<li>{escape(item)}</li>" for item in limitations)
    st.markdown(
        f"""
<div class="pg-disclaimer">
  <strong>Research limitations</strong>
  <ul style="margin:0.55rem 0 0 1.1rem;">{items}</ul>
</div>
""",
        unsafe_allow_html=True,
    )


def _extract_graphsage_baseline_delta(comparison_summary: dict[str, Any]) -> float | None:
    improvement = comparison_summary.get("graphsage_improvement", {})
    if not isinstance(improvement, dict):
        return None
    for key in [
        "f1_absolute",
        "f1_over_best_baseline",
        "f1_minus_best_non_gnn",
        "test_f1_minus_best_baseline",
    ]:
        value = _to_float(improvement.get(key))
        if value is not None:
            return value
    return None


def _extract_graphsage_interception_at_5(data: dict[str, Any]) -> float | None:
    strategies = data.get("optimization", {}).get("strategies", {})
    if isinstance(strategies, dict):
        graphsage = strategies.get("GraphSAGE", {})
        if isinstance(graphsage, dict):
            value = _to_float(graphsage.get("interception_at_5_percent"))
            if value is not None:
                return value
    curve = prepare_inspection_curve(data, include_baselines=True)
    if curve.empty:
        return None
    selected = curve[(curve["strategy"] == "GraphSAGE") & (curve["budget_percentage"] == 5)]
    if selected.empty:
        return None
    return _to_float(selected.iloc[0]["interception_rate"])


def _style_score_figure(fig: Any, title: str) -> None:
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5edf5"},
        legend_title_text="",
        margin={"l": 10, "r": 10, "t": 55, "b": 20},
        yaxis={"range": [0, 1], "gridcolor": "rgba(148, 163, 184, 0.18)"},
        xaxis={"gridcolor": "rgba(148, 163, 184, 0.08)"},
    )


def _empty_figure(title: str) -> Any:
    if go is None:
        return None
    fig = go.Figure()
    fig.update_layout(
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5edf5"},
        margin={"l": 10, "r": 10, "t": 55, "b": 20},
    )
    return fig


def _to_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(numeric):
        return None
    return numeric
