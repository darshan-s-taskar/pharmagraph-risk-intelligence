"""Risk Intelligence dashboard view for frozen GraphSAGE outputs."""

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


REQUIRED_INSPECTION_COLUMNS = {
    "inspection_rank",
    "batch_id",
    "split",
    "gnn_risk_score",
    "gnn_prediction",
    "selected_under_default_budget",
}

FORBIDDEN_COLUMNS = {
    "batch_authenticity",
    "true_source_node_id",
    "attack_types",
    "inspection_priority",
    "node_risk_label",
    "edge_risk_label",
    "y_true",
}

RISK_BAND_ORDER = ["Critical", "High", "Medium", "Low"]
SPLIT_OPTIONS = ["All", "train", "val", "test"]
METRIC_OPTIONS = {
    "Precision": "precision",
    "Recall": "recall",
    "F1": "f1",
    "PR-AUC": "pr_auc",
    "Balanced Accuracy": "balanced_accuracy",
}
MODEL_ORDER = ["GraphSAGE", "Random Forest", "LightGBM", "Rules Only", "Majority"]


def assign_risk_band(score: Any) -> str:
    """Assign the deterministic risk band for a GraphSAGE score."""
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


def validate_inspection_plan(df: pd.DataFrame) -> None:
    """Validate operational inspection-plan data before rendering."""
    forbidden = FORBIDDEN_COLUMNS.intersection(df.columns)
    if forbidden:
        raise ValueError(f"Inspection plan contains forbidden columns: {sorted(forbidden)}")
    missing = REQUIRED_INSPECTION_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Inspection plan is missing required columns: {sorted(missing)}")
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
    """Return a normalized copy of the operational inspection plan."""
    validate_inspection_plan(df)
    prepared = df.copy()
    prepared["inspection_rank"] = pd.to_numeric(prepared["inspection_rank"], errors="coerce").astype(int)
    prepared["gnn_risk_score"] = pd.to_numeric(prepared["gnn_risk_score"], errors="coerce")
    prepared["gnn_prediction"] = prepared["gnn_prediction"].map(_to_bool).astype(bool)
    prepared["selected_under_default_budget"] = prepared["selected_under_default_budget"].map(_to_bool).astype(bool)
    prepared["split"] = prepared["split"].astype(str)
    prepared["batch_id"] = prepared["batch_id"].astype(str)
    prepared["risk_band"] = prepared["gnn_risk_score"].map(assign_risk_band)
    return prepared


def filter_risk_data(
    df: pd.DataFrame,
    split_filter: str = "All",
    min_score: float = 0.0,
    risk_bands: list[str] | None = None,
) -> pd.DataFrame:
    """Apply split, minimum-score, and risk-band filters."""
    if df.empty:
        return df.copy()
    selected_bands = risk_bands or RISK_BAND_ORDER
    filtered = df.copy()
    if split_filter != "All":
        filtered = filtered[filtered["split"] == split_filter]
    filtered = filtered[filtered["gnn_risk_score"] >= float(min_score)]
    filtered = filtered[filtered["risk_band"].isin(selected_bands)]
    return filtered.reset_index(drop=True)


def compute_kpis(filtered_df: pd.DataFrame) -> dict[str, Any]:
    """Compute KPI values from the currently visible operational rows."""
    if filtered_df.empty:
        return {
            "visible_batches": 0,
            "model_flagged_batches": 0,
            "critical_risk_batches": 0,
            "mean_risk_score": None,
            "median_risk_score": None,
            "selected_under_default_budget": 0,
        }
    return {
        "visible_batches": int(len(filtered_df)),
        "model_flagged_batches": int(filtered_df["gnn_prediction"].sum()),
        "critical_risk_batches": int((filtered_df["risk_band"] == "Critical").sum()),
        "mean_risk_score": float(filtered_df["gnn_risk_score"].mean()),
        "median_risk_score": float(filtered_df["gnn_risk_score"].median()),
        "selected_under_default_budget": int(filtered_df["selected_under_default_budget"].sum()),
    }


def build_risk_band_counts(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Return ordered risk-band counts and percentages."""
    total = len(filtered_df)
    counts = filtered_df["risk_band"].value_counts().reindex(RISK_BAND_ORDER, fill_value=0) if total else pd.Series(0, index=RISK_BAND_ORDER)
    return pd.DataFrame(
        {
            "risk_band": RISK_BAND_ORDER,
            "count": [int(counts[band]) for band in RISK_BAND_ORDER],
            "percentage": [float(counts[band] / total) if total else 0.0 for band in RISK_BAND_ORDER],
        }
    )


def build_attention_queue(df: pd.DataFrame, top_n: int = 25, search_text: str = "") -> pd.DataFrame:
    """Build the ranked operational attention queue."""
    queue = df.copy()
    if search_text.strip():
        pattern = search_text.strip().casefold()
        queue = queue[queue["batch_id"].str.casefold().str.contains(pattern, regex=False)]
    queue = queue.sort_values(
        ["gnn_risk_score", "inspection_rank", "batch_id"],
        ascending=[False, True, True],
    )
    return queue.head(int(top_n)).reset_index(drop=True)


def format_attention_queue(queue_df: pd.DataFrame) -> pd.DataFrame:
    """Format the attention queue for display without ground-truth fields."""
    if queue_df.empty:
        return pd.DataFrame(
            columns=["Rank", "Batch ID", "Split", "Risk Score", "Risk Band", "Model Flag", "Default Budget Selection"]
        )
    display = pd.DataFrame(
        {
            "Rank": queue_df["inspection_rank"].astype(int),
            "Batch ID": queue_df["batch_id"].astype(str),
            "Split": queue_df["split"].astype(str),
            "Risk Score": queue_df["gnn_risk_score"].map(lambda value: f"{value:.4f}"),
            "Risk Band": queue_df["risk_band"].astype(str),
            "Model Flag": queue_df["gnn_prediction"].map(_yes_no),
            "Default Budget Selection": queue_df["selected_under_default_budget"].map(_yes_no),
        }
    )
    return display.reset_index(drop=True)


def build_attention_queue_export(queue_df: pd.DataFrame) -> pd.DataFrame:
    """Create the operational CSV export for the currently visible queue."""
    export_columns = [
        "inspection_rank",
        "batch_id",
        "split",
        "gnn_risk_score",
        "risk_band",
        "gnn_prediction",
        "selected_under_default_budget",
    ]
    export = queue_df[[column for column in export_columns if column in queue_df.columns]].copy()
    return export.drop(columns=[column for column in FORBIDDEN_COLUMNS if column in export.columns], errors="ignore")


def prepare_model_metric_data(comparison_df: pd.DataFrame, metric_label: str) -> pd.DataFrame:
    """Extract and sort model comparison values for the selected metric."""
    metric_key = METRIC_OPTIONS[metric_label]
    if comparison_df.empty or "model" not in comparison_df.columns or metric_key not in comparison_df.columns:
        return pd.DataFrame(columns=["model", "metric_value", "is_graphsage"])
    prepared = comparison_df[["model", metric_key]].copy()
    prepared["metric_value"] = pd.to_numeric(prepared[metric_key], errors="coerce")
    prepared = prepared.dropna(subset=["metric_value"])
    prepared["is_graphsage"] = prepared["model"] == "GraphSAGE"
    prepared["model_order"] = prepared["model"].map({model: index for index, model in enumerate(MODEL_ORDER)}).fillna(999)
    return prepared.sort_values(["metric_value", "model_order"], ascending=[False, True])[
        ["model", "metric_value", "is_graphsage"]
    ].reset_index(drop=True)


def find_strongest_baseline(model_metric_df: pd.DataFrame) -> dict[str, Any]:
    """Return the strongest non-GraphSAGE model for the selected metric."""
    baselines = model_metric_df[model_metric_df["model"] != "GraphSAGE"]
    if baselines.empty:
        return {"model": None, "metric_value": None}
    row = baselines.iloc[0]
    return {"model": str(row["model"]), "metric_value": float(row["metric_value"])}


def build_model_summary(comparison_df: pd.DataFrame, metric_label: str) -> dict[str, Any]:
    """Build model summary cards for GraphSAGE and the strongest baseline."""
    metric_df = prepare_model_metric_data(comparison_df, metric_label)
    graphsage_rows = metric_df[metric_df["model"] == "GraphSAGE"]
    graphsage_value = float(graphsage_rows.iloc[0]["metric_value"]) if not graphsage_rows.empty else None
    baseline = find_strongest_baseline(metric_df)
    baseline_value = baseline["metric_value"]
    improvement = graphsage_value - baseline_value if graphsage_value is not None and baseline_value is not None else None
    return {
        "graphsage_value": graphsage_value,
        "strongest_baseline_model": baseline["model"],
        "strongest_baseline_value": baseline_value,
        "absolute_improvement": improvement,
    }


def build_confusion_matrix(comparison_df: pd.DataFrame) -> dict[str, Any]:
    """Build the frozen GraphSAGE confusion matrix from aggregate counts."""
    required = {"model", "tn", "fp", "fn", "tp"}
    if comparison_df.empty or not required.issubset(comparison_df.columns):
        return {"matrix": [], "total": 0, "false_positives": None, "false_negatives": None}
    graphsage = comparison_df[comparison_df["model"] == "GraphSAGE"]
    if graphsage.empty:
        return {"matrix": [], "total": 0, "false_positives": None, "false_negatives": None}
    row = graphsage.iloc[0]
    tn, fp, fn, tp = (int(row["tn"]), int(row["fp"]), int(row["fn"]), int(row["tp"]))
    return {
        "matrix": [[tn, fp], [fn, tp]],
        "total": tn + fp + fn + tp,
        "false_positives": fp,
        "false_negatives": fn,
    }


def build_risk_insights(filtered_df: pd.DataFrame, model_summary: dict[str, Any]) -> list[str]:
    """Generate deterministic risk intelligence notes without LLMs."""
    if filtered_df.empty:
        return ["No batches match the current filters."]
    insights: list[str] = []
    elevated = filtered_df["risk_band"].isin(["Critical", "High"]).mean()
    insights.append(f"{elevated * 100:.1f}% of visible batches are in Critical or High model-risk bands.")

    flagged = filtered_df[filtered_df["gnn_prediction"]]
    if flagged.empty:
        insights.append("No visible batches are currently model-flagged for review.")
    else:
        selected_rate = flagged["selected_under_default_budget"].mean()
        insights.append(f"{selected_rate * 100:.1f}% of visible model-flagged batches are selected under the default budget.")

    split_means = filtered_df.groupby("split")["gnn_risk_score"].mean()
    if not split_means.empty:
        highest_split = str(split_means.idxmax())
        insights.append(f"The highest average visible model risk is in the {highest_split} split.")

    improvement = model_summary.get("absolute_improvement")
    baseline = model_summary.get("strongest_baseline_model")
    if improvement is not None and baseline:
        insights.append(f"GraphSAGE improves over {baseline} by {improvement:.4f} on the selected frozen metric.")
    return insights


def build_risk_distribution_figure(filtered_df: pd.DataFrame, split_filter: str) -> Any:
    """Create the risk-score distribution chart."""
    if not PLOTLY_AVAILABLE or filtered_df.empty:
        return None
    color = "split" if split_filter == "All" else None
    fig = px.histogram(
        filtered_df,
        x="gnn_risk_score",
        color=color,
        nbins=32,
        labels={"gnn_risk_score": "GraphSAGE risk score", "count": "Batch count", "split": "Split"},
        hover_data={"gnn_risk_score": ":.4f"},
    )
    for threshold in [0.40, 0.70, 0.90]:
        fig.add_vline(x=threshold, line_dash="dash", line_color="rgba(45, 212, 191, 0.55)")
    _style_figure(fig, "Risk-Score Distribution", y_title="Batch count")
    return fig


def build_risk_band_figure(band_counts: pd.DataFrame) -> Any:
    """Create the risk-band composition chart."""
    if not PLOTLY_AVAILABLE or band_counts.empty or band_counts["count"].sum() == 0:
        return None
    colors = {"Critical": "#f97316", "High": "#f59e0b", "Medium": "#38bdf8", "Low": "#2dd4bf"}
    fig = px.pie(
        band_counts,
        values="count",
        names="risk_band",
        hole=0.58,
        color="risk_band",
        color_discrete_map=colors,
        category_orders={"risk_band": RISK_BAND_ORDER},
        hover_data=["percentage"],
    )
    fig.update_traces(hovertemplate="%{label}<br>Count: %{value}<br>Share: %{customdata[0]:.2%}<extra></extra>")
    _style_figure(fig, "Risk-Band Composition")
    return fig


def build_model_metric_figure(model_metric_df: pd.DataFrame, metric_label: str) -> Any:
    """Create the selected-metric model comparison chart."""
    if not PLOTLY_AVAILABLE or model_metric_df.empty:
        return None
    colors = ["#2dd4bf" if row["is_graphsage"] else "#64748b" for _, row in model_metric_df.iterrows()]
    fig = go.Figure(
        data=[
            go.Bar(
                x=model_metric_df["metric_value"],
                y=model_metric_df["model"],
                orientation="h",
                marker={"color": colors},
                hovertemplate="%{y}<br>" + metric_label + ": %{x:.4f}<extra></extra>",
            )
        ]
    )
    _style_figure(fig, f"Frozen Model Comparison: {metric_label}", x_title=metric_label, y_title="Model")
    fig.update_layout(yaxis={"autorange": "reversed"}, xaxis={"range": [0, 1]})
    return fig


def build_confusion_matrix_figure(confusion: dict[str, Any]) -> Any:
    """Create the GraphSAGE aggregate confusion-matrix heatmap."""
    if not PLOTLY_AVAILABLE or not confusion.get("matrix"):
        return None
    z = confusion["matrix"]
    text = [[str(value) for value in row] for row in z]
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=z,
                x=["Predicted Genuine", "Predicted Counterfeit"],
                y=["Actual Genuine", "Actual Counterfeit"],
                text=text,
                texttemplate="%{text}",
                colorscale=[[0, "#0f172a"], [1, "#2dd4bf"]],
                hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>",
            )
        ]
    )
    _style_figure(fig, "GraphSAGE Confusion Matrix")
    return fig


def render_risk_intelligence(data: dict[str, Any]) -> None:
    """Render the Risk Intelligence dashboard page."""
    import streamlit as st

    _ensure_filter_defaults(st)
    _render_header()

    for error in data.get("errors", []):
        st.warning(f"{error['relative_path']}: {error['error_message']}")

    raw_plan = data.get("operations", {}).get("inspection_plan", pd.DataFrame())
    if not isinstance(raw_plan, pd.DataFrame) or raw_plan.empty:
        st.warning("Inspection-plan artifact is unavailable. Risk Intelligence will populate once data/inspection_plan.csv exists.")
        return
    try:
        plan_df = prepare_inspection_plan(raw_plan)
    except ValueError as exc:
        st.error(str(exc))
        return

    split_filter, min_score, selected_bands, top_n = _render_filter_bar(st)
    filtered = filter_risk_data(plan_df, split_filter=split_filter, min_score=min_score, risk_bands=selected_bands)

    st.markdown('<div class="pg-section-title">Risk KPIs</div>', unsafe_allow_html=True)
    _render_kpis(compute_kpis(filtered))

    st.markdown('<div class="pg-section-title">Risk Landscape</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        fig = build_risk_distribution_figure(filtered, split_filter)
        if fig is None:
            _render_chart_warning(st, filtered, "risk distribution")
        else:
            st.plotly_chart(fig, width="stretch")
        st.caption("Bands: Low < 0.40, Medium 0.40-0.69, High 0.70-0.89, Critical >= 0.90.")
    with right:
        band_counts = build_risk_band_counts(filtered)
        fig = build_risk_band_figure(band_counts)
        if fig is None:
            _render_chart_warning(st, filtered, "risk-band composition")
        else:
            st.plotly_chart(fig, width="stretch")

    st.markdown('<div class="pg-section-title">Model Performance</div>', unsafe_allow_html=True)
    comparison_df = data.get("comparison", {}).get("table", pd.DataFrame())
    metric_label = st.selectbox(
        "Model metric",
        list(METRIC_OPTIONS),
        index=list(METRIC_OPTIONS).index("F1"),
        key="risk_metric_selector",
    )
    model_metric_df = prepare_model_metric_data(comparison_df, metric_label)
    model_summary = build_model_summary(comparison_df, metric_label)
    _render_model_summary(model_summary, metric_label)
    fig = build_model_metric_figure(model_metric_df, metric_label)
    if fig is None:
        st.warning("Model comparison chart is unavailable for the selected metric.")
    else:
        st.plotly_chart(fig, width="stretch")
    strongest = model_summary.get("strongest_baseline_model")
    if strongest:
        st.caption(f"Strongest frozen non-GNN baseline for {metric_label}: {strongest}.")

    st.markdown('<div class="pg-section-title">GraphSAGE Confusion Matrix</div>', unsafe_allow_html=True)
    confusion = build_confusion_matrix(comparison_df)
    matrix_col, stats_col = st.columns([2, 1])
    with matrix_col:
        fig = build_confusion_matrix_figure(confusion)
        if fig is None:
            st.warning("GraphSAGE confusion-matrix counts are unavailable.")
        else:
            st.plotly_chart(fig, width="stretch")
    with stats_col:
        _render_confusion_stats(confusion)

    st.markdown('<div class="pg-section-title">Operational Attention Queue</div>', unsafe_allow_html=True)
    search_text = st.text_input("Batch ID search", key="risk_batch_search", placeholder="Search batch ID")
    queue = build_attention_queue(filtered, top_n=top_n, search_text=search_text)
    display_queue = format_attention_queue(queue)
    if display_queue.empty:
        st.info("No batches match the current attention-queue filters.")
    else:
        st.dataframe(display_queue, hide_index=True, width="stretch")
    export_df = build_attention_queue_export(queue)
    st.download_button(
        "Download current attention queue",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="risk_attention_queue.csv",
        mime="text/csv",
        disabled=export_df.empty,
    )

    st.markdown('<div class="pg-section-title">Risk Intelligence Insights</div>', unsafe_allow_html=True)
    _render_insights(build_risk_insights(filtered, model_summary))


def _ensure_filter_defaults(st: Any) -> None:
    defaults = {
        "risk_split_filter": "All",
        "risk_min_score": 0.0,
        "risk_bands": RISK_BAND_ORDER.copy(),
        "risk_top_n": 25,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _render_header() -> None:
    from dashboard.components.layout import render_page_header

    render_page_header(
        eyebrow="BATCH RISK OPERATIONS",
        title="Risk Intelligence",
        description="GraphSAGE-powered batch-risk monitoring and frozen model performance analysis.",
        badges=["Frozen GraphSAGE", "2,000 operational batches", "CPU inference", "Synthetic benchmark"],
        notice="Risk scores are prioritization signals and are not proof of counterfeit activity.",
    )


def _render_filter_bar(st: Any) -> tuple[str, float, list[str], int]:
    with st.container():
        col1, col2, col3, col4, col5 = st.columns([1.1, 1.4, 1.8, 1.1, 0.9])
        with col1:
            split_filter = st.selectbox("Split", SPLIT_OPTIONS, key="risk_split_filter")
        with col2:
            min_score = st.slider("Minimum risk score", 0.0, 1.0, key="risk_min_score", step=0.01)
        with col3:
            selected_bands = st.multiselect("Risk bands", RISK_BAND_ORDER, key="risk_bands")
        with col4:
            top_n = st.slider("Top-N", 10, 100, key="risk_top_n", step=5)
        with col5:
            st.write("")
            if st.button("Reset filters", key="risk_reset_filters"):
                st.session_state["risk_split_filter"] = "All"
                st.session_state["risk_min_score"] = 0.0
                st.session_state["risk_bands"] = RISK_BAND_ORDER.copy()
                st.session_state["risk_top_n"] = 25
                st.session_state["risk_batch_search"] = ""
                st.rerun()
    return split_filter, float(min_score), selected_bands or RISK_BAND_ORDER.copy(), int(top_n)


def _render_kpis(kpis: dict[str, Any]) -> None:
    import streamlit as st

    cards = [
        ("Visible batches", str(kpis["visible_batches"]), "Batches matching current filters."),
        ("Model-flagged batches", str(kpis["model_flagged_batches"]), "Visible rows with GraphSAGE prediction = 1."),
        ("Critical-risk batches", str(kpis["critical_risk_batches"]), "Visible rows with risk score >= 0.90."),
        ("Mean risk score", _format_score(kpis["mean_risk_score"]), "Average visible GraphSAGE score."),
        ("Median risk score", _format_score(kpis["median_risk_score"]), "Median visible GraphSAGE score."),
        (
            "Selected under default budget",
            str(kpis["selected_under_default_budget"]),
            "Visible rows already selected in the operational plan.",
        ),
    ]
    for row in [cards[:3], cards[3:]]:
        columns = st.columns(3)
        for column, (title, value, caption) in zip(columns, row):
            with column:
                _render_card(st, title, value, caption)


def _render_model_summary(summary: dict[str, Any], metric_label: str) -> None:
    import streamlit as st

    cards = [
        ("GraphSAGE " + metric_label, _format_score(summary.get("graphsage_value")), "Frozen GraphSAGE test metric."),
        (
            "Strongest baseline " + metric_label,
            _format_score(summary.get("strongest_baseline_value")),
            str(summary.get("strongest_baseline_model") or "Unavailable"),
        ),
        (
            "Absolute improvement",
            _format_score(summary.get("absolute_improvement")),
            "GraphSAGE minus strongest frozen baseline.",
        ),
    ]
    columns = st.columns(3)
    for column, (title, value, caption) in zip(columns, cards):
        with column:
            _render_card(st, title, value, caption)


def _render_confusion_stats(confusion: dict[str, Any]) -> None:
    import streamlit as st

    _render_card(st, "Total evaluated test batches", str(confusion.get("total", 0)), "From frozen aggregate comparison output.")
    _render_card(st, "False positives", _format_count(confusion.get("false_positives")), "Genuine batches predicted counterfeit.")
    _render_card(st, "False negatives", _format_count(confusion.get("false_negatives")), "Counterfeit batches predicted genuine.")


def _render_insights(insights: list[str]) -> None:
    import streamlit as st

    columns = st.columns(2)
    for index, insight in enumerate(insights):
        with columns[index % 2]:
            _render_card(st, "Artifact-derived insight", "", insight)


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


def _render_chart_warning(st: Any, filtered_df: pd.DataFrame, chart_name: str) -> None:
    if filtered_df.empty:
        st.info(f"No data remains for the {chart_name} after filtering.")
    elif not PLOTLY_AVAILABLE:
        st.warning("Plotly is unavailable in the active Python environment.")
    else:
        st.warning(f"The {chart_name} could not be rendered.")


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


def _format_score(value: Any) -> str:
    numeric = _to_float(value)
    return "Unavailable" if numeric is None else f"{numeric:.4f}"


def _format_count(value: Any) -> str:
    numeric = _to_float(value)
    return "Unavailable" if numeric is None else str(int(numeric))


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
    return "Yes" if bool(value) else "No"
