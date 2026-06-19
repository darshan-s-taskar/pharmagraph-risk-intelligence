"""Inspection Optimizer dashboard view for frozen budget-evaluation artifacts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from html import escape
from math import ceil, isfinite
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
CURVE_REQUIRED_COLUMNS = {"strategy", "budget_percentage", "budget_count", "interception_rate"}
SUMMARY_REQUIRED_COLUMNS = {"strategy", "normalized_interception_auc"}
PLAN_REQUIRED_COLUMNS = {"inspection_rank", "batch_id", "gnn_risk_score"}
STRATEGY_ORDER = ["GraphSAGE", "LightGBM", "FIFO", "Random Expected"]
STRATEGY_COLORS = {
    "GraphSAGE": "#2dd4bf",
    "LightGBM": "#60a5fa",
    "FIFO": "#f59e0b",
    "Random Expected": "#94a3b8",
}
RISK_BAND_ORDER = ["Critical", "High", "Medium", "Low"]
SAFE_BATCH_METADATA_COLUMNS = [
    "batch_id",
    "drug_id",
    "drug_name",
    "quantity",
    "manufacturing_date",
    "manufacture_date",
    "expiry_date",
    "declared_manufacturer",
    "serialization_id",
    "serial_id",
]
KEY_BUDGET_COLUMNS = [
    "interception_at_1_percent",
    "interception_at_5_percent",
    "interception_at_10_percent",
    "interception_at_20_percent",
    "interception_at_30_percent",
]


def check_forbidden_columns(df: pd.DataFrame, context: str) -> None:
    """Reject hidden labels and ground-truth-only fields."""
    forbidden = FORBIDDEN_COLUMNS.intersection(df.columns)
    if forbidden:
        raise ValueError(f"{context} contains forbidden columns: {sorted(forbidden)}")


def validate_optimization_summary(summary: dict[str, Any]) -> list[str]:
    """Return missing logical sections from optimization.json."""
    missing: list[str] = []
    for key in ["strategies", "best_strategy", "test_batch_count", "test_counterfeit_count"]:
        if key not in summary:
            missing.append(key)
    if "budget_range_percent" not in summary and "budget_schedule" not in summary:
        missing.append("budget_range_percent")
    return missing


def normalize_strategy_name(value: Any) -> str:
    """Normalize strategy names used across optimization artifacts."""
    text = str(value).strip()
    compact = text.lower().replace("_", " ").replace("-", " ")
    if "graphsage" in compact or compact == "gnn":
        return "GraphSAGE"
    if "lightgbm" in compact or "light gbm" in compact:
        return "LightGBM"
    if compact == "fifo" or "first come" in compact:
        return "FIFO"
    if "random" in compact:
        return "Random Expected"
    return text


def validate_interception_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize interception-curve rows."""
    check_forbidden_columns(df, "interception curve")
    missing = CURVE_REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Interception curve is missing required columns: {sorted(missing)}")
    prepared = df.copy()
    prepared["strategy"] = prepared["strategy"].map(normalize_strategy_name)
    prepared["budget_percentage"] = pd.to_numeric(prepared["budget_percentage"], errors="coerce")
    prepared["budget_count"] = pd.to_numeric(prepared["budget_count"], errors="coerce")
    prepared["interception_rate"] = pd.to_numeric(prepared["interception_rate"], errors="coerce")
    if prepared["budget_percentage"].isna().any() or not prepared["budget_percentage"].map(isfinite).all():
        raise ValueError("budget_percentage values must be numeric and finite.")
    if (prepared["budget_percentage"] <= 0).any():
        raise ValueError("budget_percentage values must be positive.")
    if prepared["budget_count"].isna().any() or not prepared["budget_count"].map(isfinite).all():
        raise ValueError("budget_count values must be numeric and finite.")
    if (prepared["budget_count"] < 0).any():
        raise ValueError("budget_count values must be non-negative.")
    if prepared["interception_rate"].isna().any() or not prepared["interception_rate"].map(isfinite).all():
        raise ValueError("interception_rate values must be numeric and finite.")
    if not prepared["interception_rate"].between(0, 1).all():
        raise ValueError("interception_rate values must be between 0 and 1.")
    for column in [
        "total_test_batches",
        "total_counterfeit_batches",
        "intercepted_counterfeit_count",
        "missed_counterfeit_count",
        "precision_at_k",
        "false_inspection_count",
        "lift_vs_random",
    ]:
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    prepared["_strategy_order"] = prepared["strategy"].map(_strategy_order_index)
    return prepared.sort_values(["budget_percentage", "_strategy_order", "strategy"]).drop_duplicates(
        ["strategy", "budget_percentage"], keep="first"
    ).drop(columns=["_strategy_order"]).reset_index(drop=True)


def validate_strategy_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize inspection-budget summary rows."""
    check_forbidden_columns(df, "strategy summary")
    missing = SUMMARY_REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Inspection budget summary is missing required columns: {sorted(missing)}")
    prepared = df.copy()
    prepared["strategy"] = prepared["strategy"].map(normalize_strategy_name)
    prepared["normalized_interception_auc"] = pd.to_numeric(prepared["normalized_interception_auc"], errors="coerce")
    if prepared["normalized_interception_auc"].isna().any() or not prepared["normalized_interception_auc"].map(isfinite).all():
        raise ValueError("normalized_interception_auc values must be numeric and finite.")
    for column in ["partial_interception_auc", *KEY_BUDGET_COLUMNS, "budget_to_50_percent_interception", "budget_to_80_percent_interception", "budget_to_100_percent_interception"]:
        if column in prepared.columns:
            prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    prepared["_strategy_order"] = prepared["strategy"].map(_strategy_order_index)
    return prepared.sort_values(["_strategy_order", "strategy"]).drop_duplicates("strategy", keep="first").drop(columns=["_strategy_order"]).reset_index(drop=True)


def validate_inspection_plan(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize operational inspection-plan rows."""
    check_forbidden_columns(df, "inspection plan")
    missing = PLAN_REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Inspection plan is missing required columns: {sorted(missing)}")
    prepared = df.copy()
    prepared["batch_id"] = prepared["batch_id"].astype(str).str.strip()
    if prepared["batch_id"].eq("").any():
        raise ValueError("batch_id values must be non-empty.")
    prepared["inspection_rank"] = pd.to_numeric(prepared["inspection_rank"], errors="coerce")
    if prepared["inspection_rank"].isna().any() or not prepared["inspection_rank"].map(isfinite).all() or (prepared["inspection_rank"] <= 0).any():
        raise ValueError("inspection_rank values must be positive numeric values.")
    prepared["gnn_risk_score"] = pd.to_numeric(prepared["gnn_risk_score"], errors="coerce")
    if prepared["gnn_risk_score"].isna().any() or not prepared["gnn_risk_score"].map(isfinite).all():
        raise ValueError("gnn_risk_score values must be numeric and finite.")
    if not prepared["gnn_risk_score"].between(0, 1).all():
        raise ValueError("gnn_risk_score values must be between 0 and 1.")
    if "split" not in prepared.columns:
        prepared["split"] = "unknown"
    if "gnn_prediction" not in prepared.columns:
        prepared["gnn_prediction"] = False
    if "selected_under_default_budget" not in prepared.columns:
        prepared["selected_under_default_budget"] = False
    prepared["split"] = prepared["split"].astype(str)
    prepared["gnn_prediction"] = prepared["gnn_prediction"].map(normalize_bool)
    prepared["selected_under_default_budget"] = prepared["selected_under_default_budget"].map(normalize_bool)
    prepared["risk_band"] = prepared["gnn_risk_score"].map(assign_risk_band)
    prepared = prepared.sort_values(["inspection_rank", "gnn_risk_score", "batch_id"], ascending=[True, False, True])
    prepared = prepared.drop_duplicates("batch_id", keep="first")
    prepared["inspection_rank"] = prepared["inspection_rank"].astype(int)
    return prepared.reset_index(drop=True)


def normalize_bool(value: Any) -> bool:
    """Convert common boolean-like dashboard values to bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and isfinite(float(value)):
        return bool(int(value))
    return str(value).strip().lower() in {"true", "1", "yes", "y", "selected", "model flagged"}


def assign_risk_band(score: Any) -> str:
    """Assign the dashboard display risk band."""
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


def filter_operational_plan(
    df: pd.DataFrame,
    split_filter: str = "All",
    batch_search: str = "",
    min_score: float = 0.0,
    model_flag_filter: str = "All batches",
    risk_bands: list[str] | None = None,
) -> pd.DataFrame:
    """Apply planner filters to the operational inspection plan."""
    if df.empty:
        return df.copy()
    selected_bands = risk_bands or RISK_BAND_ORDER
    filtered = df.copy()
    if split_filter != "All" and "split" in filtered.columns:
        filtered = filtered[filtered["split"] == split_filter]
    if batch_search.strip():
        filtered = filtered[filtered["batch_id"].str.casefold().str.contains(batch_search.strip().casefold(), regex=False)]
    filtered = filtered[filtered["gnn_risk_score"] >= float(min_score)]
    if model_flag_filter == "Model flagged":
        filtered = filtered[filtered["gnn_prediction"]]
    elif model_flag_filter == "Not model flagged":
        filtered = filtered[~filtered["gnn_prediction"]]
    filtered = filtered[filtered["risk_band"].isin(selected_bands)]
    return filtered.sort_values(["inspection_rank", "gnn_risk_score", "batch_id"], ascending=[True, False, True]).reset_index(drop=True)


def budget_count_from_count(value: int | float, total_batches: int) -> int:
    """Convert count-mode budget to a valid selection count."""
    if total_batches <= 0:
        return 0
    return max(1, min(int(value), int(total_batches)))


def budget_count_from_percentage(percentage: int | float, total_batches: int) -> int:
    """Convert percentage-mode budget to a valid selection count."""
    if total_batches <= 0:
        return 0
    return max(1, min(int(ceil(float(percentage) / 100.0 * total_batches)), int(total_batches)))


def select_top_k_operational(df: pd.DataFrame, budget_count: int) -> pd.DataFrame:
    """Select the highest-ranked eligible operational rows."""
    if df.empty or budget_count <= 0:
        return df.head(0).copy()
    return df.sort_values(["inspection_rank", "gnn_risk_score", "batch_id"], ascending=[True, False, True]).head(int(budget_count)).reset_index(drop=True)


def calculate_effective_budget(requested_budget: int, eligible_count: int) -> int:
    """Return the actual number selected under current filters."""
    if eligible_count <= 0:
        return 0
    return min(max(int(requested_budget), 1), int(eligible_count))


def calculate_selected_risk_threshold(selected_df: pd.DataFrame) -> float | None:
    """Return the minimum selected risk score."""
    if selected_df.empty:
        return None
    return float(selected_df["gnn_risk_score"].min())


def calculate_portfolio_kpis(
    selected_df: pd.DataFrame,
    eligible_count: int,
    full_count: int,
    minutes_per_review: int,
) -> dict[str, Any]:
    """Calculate operational planning KPIs from selected rows."""
    selected_count = int(len(selected_df))
    return {
        "selected_batches": selected_count,
        "mean_selected_risk_score": _safe_mean(selected_df, "gnn_risk_score"),
        "minimum_selected_risk_score": float(selected_df["gnn_risk_score"].min()) if not selected_df.empty else None,
        "maximum_selected_risk_score": float(selected_df["gnn_risk_score"].max()) if not selected_df.empty else None,
        "model_flagged_share": float(selected_df["gnn_prediction"].mean()) if not selected_df.empty and "gnn_prediction" in selected_df.columns else None,
        "critical_risk_share": float((selected_df["risk_band"] == "Critical").mean()) if not selected_df.empty else None,
        "highest_inspection_rank_included": int(selected_df["inspection_rank"].max()) if not selected_df.empty else None,
        "workload_hours": estimate_workload_hours(selected_count, minutes_per_review),
        "eligible_portfolio_count": int(eligible_count),
        "full_portfolio_count": int(full_count),
        "percent_eligible_selected": float(selected_count / eligible_count) if eligible_count else 0.0,
        "percent_full_selected": float(selected_count / full_count) if full_count else 0.0,
    }


def estimate_workload_hours(selected_count: int, minutes_per_review: int) -> float:
    """Estimate analyst review hours from a display-only assumption."""
    return float(selected_count * int(minutes_per_review) / 60.0)


def nearest_available_budget(curve_df: pd.DataFrame, requested_budget: int | float) -> float | None:
    """Return the nearest available budget percentage from a curve."""
    if curve_df.empty or "budget_percentage" not in curve_df.columns:
        return None
    budgets = sorted(curve_df["budget_percentage"].dropna().unique().tolist())
    if not budgets:
        return None
    return float(sorted(budgets, key=lambda value: (abs(float(value) - float(requested_budget)), float(value)))[0])


def selected_budget_metrics(curve_df: pd.DataFrame, budget_percentage: int | float) -> pd.DataFrame:
    """Extract all strategy rows for the nearest available budget."""
    selected_budget = nearest_available_budget(curve_df, budget_percentage)
    if selected_budget is None:
        return pd.DataFrame()
    return curve_df[curve_df["budget_percentage"] == selected_budget].sort_values(
        ["strategy"], key=lambda series: series.map(_strategy_order_index)
    ).reset_index(drop=True)


def filter_scenarios(
    curve_df: pd.DataFrame,
    budget_percentages: list[int | float],
    strategies: list[str],
) -> pd.DataFrame:
    """Filter aggregate curve rows to selected scenario budgets and strategies."""
    if curve_df.empty:
        return curve_df.copy()
    normalized = [normalize_strategy_name(strategy) for strategy in strategies]
    selected_budgets = {float(value) for value in budget_percentages}
    return curve_df[
        curve_df["strategy"].isin(normalized) & curve_df["budget_percentage"].astype(float).isin(selected_budgets)
    ].copy().reset_index(drop=True)


def smallest_budget_reaching(curve_df: pd.DataFrame, strategy: str, target_rate: float) -> float | None:
    """Return the smallest budget percentage reaching a target interception rate."""
    if curve_df.empty:
        return None
    rows = curve_df[curve_df["strategy"] == normalize_strategy_name(strategy)].sort_values("budget_percentage")
    reached = rows[rows["interception_rate"] >= float(target_rate)]
    if reached.empty:
        return None
    return float(reached.iloc[0]["budget_percentage"])


def compare_graphsage_lightgbm_at_budget(curve_df: pd.DataFrame, budget_percentage: int | float, tolerance: float = 1e-9) -> str:
    """Compare GraphSAGE and LightGBM interception at a selected budget."""
    rows = selected_budget_metrics(curve_df, budget_percentage)
    values = {row["strategy"]: float(row["interception_rate"]) for _, row in rows.iterrows()}
    graphsage = values.get("GraphSAGE")
    lightgbm = values.get("LightGBM")
    if graphsage is None or lightgbm is None:
        return "unavailable"
    if abs(graphsage - lightgbm) <= tolerance:
        return "equals"
    return "exceeds" if graphsage > lightgbm else "trails"


def safe_export_inspection_plan(df: pd.DataFrame) -> pd.DataFrame:
    """Return selected operational rows safe for CSV export."""
    check_forbidden_columns(df, "inspection plan export")
    return df.drop(columns=list(FORBIDDEN_COLUMNS.intersection(df.columns)), errors="ignore").copy()


def build_planning_manifest(
    requested_budget_mode: str,
    requested_budget_value: int | float,
    effective_selected_count: int,
    active_filters: dict[str, Any],
    selected_risk_threshold: float | None,
    portfolio_metrics: dict[str, Any],
    selected_batch_ids: list[str],
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Build a safe JSON planning manifest for the current operational selection."""
    manifest = {
        "requested_budget_mode": requested_budget_mode,
        "requested_budget_value": requested_budget_value,
        "effective_selected_count": int(effective_selected_count),
        "active_filters": _strip_forbidden(active_filters),
        "selected_risk_threshold": selected_risk_threshold,
        "aggregate_portfolio_metrics": _strip_forbidden(portfolio_metrics),
        "selected_safe_batch_ids": [str(batch_id) for batch_id in selected_batch_ids],
        "generation_timestamp": timestamp or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "disclaimer": "Operational plan contains model scores and rankings only; it does not expose ground truth.",
    }
    _reject_forbidden_recursive(manifest)
    return manifest


def build_scenario_export(scenario_df: pd.DataFrame) -> pd.DataFrame:
    """Return aggregate scenario rows safe for CSV export."""
    check_forbidden_columns(scenario_df, "scenario export")
    export_columns = [
        "strategy",
        "budget_percentage",
        "budget_count",
        "interception_rate",
        "precision_at_k",
        "false_inspection_count",
        "lift_vs_random",
    ]
    existing = [column for column in export_columns if column in scenario_df.columns]
    return scenario_df[existing].copy()


def format_metric(value: Any, display_format: str = "Decimal") -> str:
    """Format a rate as decimal or percentage."""
    numeric = _to_float(value)
    if numeric is None:
        return "Unavailable"
    if display_format == "Percentage":
        return f"{numeric * 100:.2f}%"
    return f"{numeric:.4f}"


def format_nullable_budget(value: Any) -> str:
    """Format a target budget value with a safe null label."""
    numeric = _to_float(value)
    if numeric is None:
        return "Not reached"
    return f"{numeric:.0f}%"


def optimizer_data_empty(curve_df: pd.DataFrame, plan_df: pd.DataFrame) -> bool:
    """Return whether the page has no optimizer data to display."""
    return curve_df.empty and plan_df.empty


def build_safe_plan_display(selected_df: pd.DataFrame, batches_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Format selected operational rows for the inspection queue."""
    if selected_df.empty:
        return pd.DataFrame(
            columns=[
                "Selected order",
                "Inspection rank",
                "Batch ID",
                "Split",
                "GraphSAGE risk score",
                "Risk band",
                "Model flag",
                "Selected under default budget",
                "Selected under current budget",
            ]
        )
    display_df = selected_df.copy()
    if batches_df is not None and not batches_df.empty:
        check_forbidden_columns(batches_df, "batch metadata")
        safe_columns = [column for column in SAFE_BATCH_METADATA_COLUMNS if column in batches_df.columns]
        if "batch_id" in safe_columns:
            display_df = display_df.merge(batches_df[safe_columns].drop_duplicates("batch_id"), on="batch_id", how="left")
    display = pd.DataFrame(
        {
            "Selected order": range(1, len(display_df) + 1),
            "Inspection rank": display_df["inspection_rank"].astype(int),
            "Batch ID": display_df["batch_id"].astype(str),
            "Split": display_df.get("split", pd.Series(["unknown"] * len(display_df))).astype(str),
            "GraphSAGE risk score": display_df["gnn_risk_score"].map(lambda value: f"{float(value):.4f}"),
            "Risk band": display_df["risk_band"].astype(str),
            "Model flag": display_df["gnn_prediction"].map(_yes_no),
            "Selected under default budget": display_df["selected_under_default_budget"].map(_yes_no),
            "Selected under current budget": ["Yes"] * len(display_df),
        }
    )
    for column in SAFE_BATCH_METADATA_COLUMNS:
        if column != "batch_id" and column in display_df.columns:
            display[column.replace("_", " ").title()] = display_df[column].map(_clean_scalar)
    return display


def build_research_insights(summary: dict[str, Any], curve_df: pd.DataFrame) -> list[str]:
    """Generate deterministic budget-optimization interpretation text."""
    insights: list[str] = []
    strategies = summary.get("strategies", {}) if isinstance(summary.get("strategies"), dict) else {}
    graphsage = strategies.get("GraphSAGE", {})
    at_5 = _to_float(graphsage.get("interception_at_5_percent"))
    if at_5 is not None:
        insights.append(f"At a 5% inspection budget, GraphSAGE intercepted {at_5 * 100:.1f}% of counterfeit test batches in the frozen evaluation.")
    complete = _to_float(graphsage.get("budget_to_100_percent_interception")) or smallest_budget_reaching(curve_df, "GraphSAGE", 1.0)
    if complete is not None:
        insights.append(f"GraphSAGE reached complete interception by a {complete:.0f}% test-set budget.")
    state = compare_graphsage_lightgbm_at_budget(curve_df, 10)
    if state == "equals":
        insights.append("GraphSAGE and LightGBM performed similarly at the 10% budget.")
    elif state == "exceeds":
        insights.append("GraphSAGE exceeded LightGBM at the 10% budget in this frozen evaluation.")
    elif state == "trails":
        insights.append("GraphSAGE trailed LightGBM at the 10% budget in this frozen evaluation.")
    fifo_50 = smallest_budget_reaching(curve_df, "FIFO", 0.5)
    random_50 = smallest_budget_reaching(curve_df, "Random Expected", 0.5)
    if fifo_50 is None and random_50 is None:
        insights.append("FIFO and random allocation did not reach 50% interception within the evaluated budget range.")
    insights.append("Operational planning uses model scores only and does not reveal actual outcomes.")
    return insights


def render_inspection_optimizer(data: dict[str, Any]) -> None:
    """Render the Inspection Optimizer dashboard page."""
    import streamlit as st

    _render_header()
    for error in data.get("errors", []):
        st.warning(f"{error['relative_path']}: {error['error_message']}")

    summary = data.get("optimization", {})
    operations = data.get("operations", {})
    missing_sections = validate_optimization_summary(summary)
    if missing_sections:
        st.warning(f"Optimization summary is missing: {', '.join(missing_sections)}.")

    try:
        curve_df = validate_interception_curve(operations.get("interception_curve", pd.DataFrame()))
    except ValueError as exc:
        st.error(str(exc))
        curve_df = pd.DataFrame()
    try:
        summary_df = validate_strategy_summary(operations.get("inspection_budget_summary", pd.DataFrame()))
    except ValueError as exc:
        st.error(str(exc))
        summary_df = pd.DataFrame()
    try:
        plan_df = validate_inspection_plan(operations.get("inspection_plan", pd.DataFrame()))
    except ValueError as exc:
        st.error(str(exc))
        plan_df = pd.DataFrame()

    if optimizer_data_empty(curve_df, plan_df):
        st.info("Inspection optimizer artifacts are unavailable. Generate Day 12 outputs to populate this page.")
        return

    tab1, tab2, tab3 = st.tabs(["Budget Performance", "Operational Inspection Plan", "Scenario Comparison"])
    with tab1:
        _render_budget_performance_tab(st, summary, curve_df, summary_df, plan_df)
    with tab2:
        _render_operational_plan_tab(st, summary, plan_df, operations.get("batches", pd.DataFrame()))
    with tab3:
        _render_scenario_tab(st, curve_df)


def _render_header() -> None:
    from dashboard.components.layout import render_page_header

    render_page_header(
        eyebrow="RISK-BASED INSPECTION ALLOCATION",
        title="Inspection Optimizer",
        description=(
            "Budget-constrained prioritization of pharmaceutical batches using frozen GraphSAGE "
            "risk scores and operational inspection capacity."
        ),
        badges=["Budget Optimization", "GraphSAGE Ranking", "Operational Planning", "Post-hoc Evaluation"],
        notice=(
            "Evaluation curves use post-hoc test labels from frozen experiment artifacts. "
            "The operational inspection plan contains model scores and rankings only and does not expose ground truth."
        ),
    )


def _render_budget_performance_tab(st: Any, summary: dict[str, Any], curve_df: pd.DataFrame, summary_df: pd.DataFrame, plan_df: pd.DataFrame) -> None:
    st.markdown('<div class="pg-section-title">Protocol Summary</div>', unsafe_allow_html=True)
    default_budget = _default_budget(summary, plan_df)
    protocol_cards = _protocol_cards(summary, default_budget)
    _render_card_rows(protocol_cards, 4)

    display_format = st.radio(
        "Metric display format",
        ["Decimal", "Percentage"],
        key="optimizer_metric_display",
        horizontal=True,
    )
    st.markdown('<div class="pg-section-title">GraphSAGE Budget KPIs</div>', unsafe_allow_html=True)
    graphsage_metrics = _strategy_summary_from_json(summary, "GraphSAGE")
    _render_graphsage_kpis(st, graphsage_metrics, display_format)

    if curve_df.empty:
        st.warning("Interception curve is unavailable.")
    else:
        available_strategies = [strategy for strategy in STRATEGY_ORDER if strategy in set(curve_df["strategy"])]
        selected_strategies = st.multiselect(
            "Strategies shown",
            available_strategies,
            default=available_strategies,
            key="optimizer_curve_strategies",
        )
        min_budget = int(curve_df["budget_percentage"].min())
        max_budget = int(curve_df["budget_percentage"].max())
        selected_budget = st.slider("Selected research budget (%)", min_budget, max_budget, value=min(5, max_budget), step=1, key="optimizer_selected_budget")
        visible_curve = curve_df[curve_df["strategy"].isin(selected_strategies)] if selected_strategies else curve_df.head(0)
        fig = _interception_curve_figure(visible_curve, selected_budget)
        if fig is None:
            st.warning("Interception curve cannot be rendered in this environment.")
        else:
            st.plotly_chart(fig, width="stretch")
        st.markdown('<div class="pg-section-title">Selected-Budget Comparison</div>', unsafe_allow_html=True)
        selected_rows = selected_budget_metrics(curve_df, selected_budget)
        _render_selected_budget_cards(st, selected_rows, display_format)

    st.markdown('<div class="pg-section-title">Strategy Summary Comparison</div>', unsafe_allow_html=True)
    if summary_df.empty:
        st.warning("Strategy summary table is unavailable.")
    else:
        left, right = st.columns(2)
        with left:
            fig = _auc_figure(summary_df)
            st.plotly_chart(fig, width="stretch") if fig is not None else st.dataframe(summary_df, hide_index=True, width="stretch")
        with right:
            fig = _key_budget_figure(summary_df)
            st.plotly_chart(fig, width="stretch") if fig is not None else st.dataframe(summary_df, hide_index=True, width="stretch")
        st.dataframe(_format_summary_table(summary_df), hide_index=True, width="stretch")
        _render_improvement_cards(st, summary_df)

    st.markdown('<div class="pg-section-title">Research Interpretation</div>', unsafe_allow_html=True)
    _render_insights(st, build_research_insights(summary, curve_df))
    _render_limitations(st)


def _render_operational_plan_tab(st: Any, summary: dict[str, Any], plan_df: pd.DataFrame, batches_df: pd.DataFrame) -> None:
    if plan_df.empty:
        st.warning("Operational inspection plan is unavailable.")
        return
    _ensure_planner_defaults(st, summary, plan_df)
    st.markdown('<div class="pg-section-title">Planning Controls</div>', unsafe_allow_html=True)
    controls = _render_planning_controls(st, summary, plan_df)
    filtered = filter_operational_plan(
        plan_df,
        split_filter=controls["split_filter"],
        batch_search=controls["batch_search"],
        min_score=controls["min_score"],
        model_flag_filter=controls["model_flag_filter"],
        risk_bands=controls["risk_bands"],
    )
    requested_count = controls["requested_count"]
    effective_count = calculate_effective_budget(requested_count, len(filtered))
    if len(filtered) < requested_count and len(filtered) > 0:
        st.warning("Current filters reduce the eligible portfolio below the requested budget; all eligible rows are selected.")
    selected = select_top_k_operational(filtered, effective_count)
    threshold = calculate_selected_risk_threshold(selected)
    kpis = calculate_portfolio_kpis(selected, len(filtered), len(plan_df), controls["minutes_per_review"])

    st.markdown('<div class="pg-section-title">Budget Semantics</div>', unsafe_allow_html=True)
    _render_card_rows(
        [
            ("Requested budget", str(requested_count), "Requested operational inspection capacity."),
            ("Effective selected count", str(effective_count), "Rows selected after filters."),
            ("Eligible portfolio", str(len(filtered)), "Rows matching active filters."),
            ("Eligible share selected", format_metric(kpis["percent_eligible_selected"], "Percentage"), "Share of eligible portfolio."),
            ("Full plan share selected", format_metric(kpis["percent_full_selected"], "Percentage"), "Share of all operational rows."),
            ("Risk threshold", _format_score(threshold), "Minimum selected GraphSAGE risk score."),
        ],
        3,
    )

    st.markdown('<div class="pg-section-title">Operational KPIs</div>', unsafe_allow_html=True)
    _render_operational_kpis(st, kpis)

    st.markdown('<div class="pg-section-title">Inspection Threshold Visualization</div>', unsafe_allow_html=True)
    fig = _ranked_risk_figure(filtered, selected, effective_count, threshold)
    if fig is None:
        st.info("No eligible batches remain after filters.")
    else:
        st.plotly_chart(fig, width="stretch")

    st.markdown('<div class="pg-section-title">Selected Portfolio Composition</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        fig = _composition_figure(selected, "split", "Selected Batches by Split")
        _render_chart_or_empty(st, fig, selected, "split composition")
    with col2:
        fig = _composition_figure(selected, "risk_band", "Selected Batches by Risk Band")
        _render_chart_or_empty(st, fig, selected, "risk-band composition")
    with col3:
        status_df = selected.copy()
        if not status_df.empty:
            status_df["model_flag_status"] = status_df["gnn_prediction"].map(lambda value: "Model flagged" if value else "Not model flagged")
        fig = _composition_figure(status_df, "model_flag_status", "Selected Model-Flag Status")
        _render_chart_or_empty(st, fig, status_df, "model-flag composition")

    st.markdown('<div class="pg-section-title">Cumulative Risk-Priority Curve</div>', unsafe_allow_html=True)
    fig = _cumulative_risk_figure(filtered)
    if fig is not None:
        st.plotly_chart(fig, width="stretch")
    st.caption("This is a risk-priority concentration view, not a counterfeit-interception estimate.")

    st.markdown('<div class="pg-section-title">Operational Inspection Queue</div>', unsafe_allow_html=True)
    display_queue = build_safe_plan_display(selected, batches_df)
    if display_queue.empty:
        st.info("No batches match the current planner filters.")
    else:
        st.dataframe(display_queue, hide_index=True, width="stretch")

    export_df = safe_export_inspection_plan(selected)
    manifest = build_planning_manifest(
        controls["budget_mode"],
        controls["budget_value"],
        effective_count,
        {
            "split_filter": controls["split_filter"],
            "batch_search": controls["batch_search"],
            "minimum_risk_score": controls["min_score"],
            "model_flag_filter": controls["model_flag_filter"],
            "risk_bands": controls["risk_bands"],
        },
        threshold,
        kpis,
        selected["batch_id"].astype(str).tolist(),
    )
    filename_count = max(effective_count, 0)
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download Current Inspection Plan",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"inspection_plan_budget_{filename_count}.csv",
            mime="text/csv",
            disabled=export_df.empty,
        )
    with col2:
        st.download_button(
            "Download Planning Manifest",
            data=json.dumps(manifest, indent=2, sort_keys=True, default=str).encode("utf-8"),
            file_name=f"inspection_plan_budget_{filename_count}.json",
            mime="application/json",
            disabled=export_df.empty,
        )


def _render_scenario_tab(st: Any, curve_df: pd.DataFrame) -> None:
    if curve_df.empty:
        st.warning("Scenario comparison requires results/interception_curve.csv.")
        return
    available_budgets = sorted(int(value) for value in curve_df["budget_percentage"].dropna().unique().tolist())
    default_budgets = [value for value in [1, 5, 10, 20, 30] if value in available_budgets]
    available_strategies = [strategy for strategy in STRATEGY_ORDER if strategy in set(curve_df["strategy"])]
    budgets = st.multiselect("Scenario budget percentages", available_budgets, default=default_budgets, key="optimizer_scenario_budgets")
    if len(budgets) < 2:
        st.warning("Select at least two budget percentages for scenario comparison.")
    strategies = st.multiselect("Scenario strategies", available_strategies, default=available_strategies, key="optimizer_scenario_strategies")
    scenario_df = filter_scenarios(curve_df, budgets, strategies)
    if scenario_df.empty:
        st.info("No scenario rows match the current selections.")
        return

    fig = _scenario_heatmap_figure(scenario_df)
    if fig is not None:
        st.plotly_chart(fig, width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        precision_df = scenario_df[scenario_df["strategy"] != "Random Expected"]
        fig = _precision_budget_figure(precision_df)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
    with col2:
        fig = _false_inspection_figure(scenario_df)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
    fig = _interception_false_map_figure(scenario_df)
    if fig is not None:
        st.plotly_chart(fig, width="stretch")

    st.markdown('<div class="pg-section-title">Scenario Recommendation Panel</div>', unsafe_allow_html=True)
    _render_scenario_recommendations(st, curve_df, budgets)
    export_df = build_scenario_export(scenario_df)
    st.download_button(
        "Download Scenario Comparison",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="inspection_scenario_comparison.csv",
        mime="text/csv",
        disabled=export_df.empty,
    )


def _render_planning_controls(st: Any, summary: dict[str, Any], plan_df: pd.DataFrame) -> dict[str, Any]:
    default_budget = _default_budget(summary, plan_df)
    split_options = ["All"] + sorted(plan_df["split"].dropna().astype(str).unique().tolist())
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        budget_mode = st.selectbox("Budget mode", ["Inspection count", "Percentage of operational portfolio"], key="optimizer_budget_mode")
    with col2:
        if budget_mode == "Inspection count":
            budget_value = st.number_input(
                "Inspection budget",
                min_value=1,
                max_value=max(len(plan_df), 1),
                value=min(default_budget, max(len(plan_df), 1)),
                step=1,
                key="optimizer_budget_count",
            )
            requested_count = budget_count_from_count(budget_value, len(plan_df))
        else:
            default_percent = max(1, min(30, int(round(default_budget / max(len(plan_df), 1) * 100))))
            budget_value = st.slider("Inspection budget (%)", 1, 30, value=default_percent, step=1, key="optimizer_budget_percent")
            requested_count = budget_count_from_percentage(budget_value, len(plan_df))
    with col3:
        split_filter = st.selectbox("Split filter", split_options, key="optimizer_split_filter")
    with col4:
        minutes_per_review = st.selectbox("Minutes per inspection review", [15, 30, 45, 60], index=1, key="optimizer_minutes")
    st.caption("Split filtering is for prototype exploration. The operational ranking remains frozen.")

    col1, col2, col3, col4, col5 = st.columns([1.3, 1.1, 1.2, 1.7, 0.9])
    with col1:
        batch_search = st.text_input("Batch search", key="optimizer_batch_search", placeholder="Search batch ID")
    with col2:
        min_score = st.slider("Minimum risk score", 0.0, 1.0, value=float(st.session_state.get("optimizer_min_score", 0.0)), step=0.01, key="optimizer_min_score")
    with col3:
        model_flag_filter = st.selectbox("Model flag filter", ["All batches", "Model flagged", "Not model flagged"], key="optimizer_model_flag_filter")
    with col4:
        risk_bands = st.multiselect("Risk bands", RISK_BAND_ORDER, key="optimizer_risk_bands")
    with col5:
        st.write("")
        if st.button("Reset planner", key="optimizer_reset_planner"):
            _reset_planner_state(st)
            st.rerun()
    return {
        "budget_mode": budget_mode,
        "budget_value": int(budget_value),
        "requested_count": int(requested_count),
        "split_filter": split_filter,
        "batch_search": batch_search,
        "min_score": float(min_score),
        "model_flag_filter": model_flag_filter,
        "risk_bands": risk_bands or RISK_BAND_ORDER.copy(),
        "minutes_per_review": int(minutes_per_review),
    }


def _protocol_cards(summary: dict[str, Any], default_budget: int) -> list[tuple[str, str, str]]:
    budget_range = summary.get("budget_range_percent", {}) if isinstance(summary.get("budget_range_percent"), dict) else {}
    quality = summary.get("quality_checks", {}) if isinstance(summary.get("quality_checks"), dict) else {}
    range_text = (
        f"{budget_range.get('start', '?')}%-{budget_range.get('stop', '?')}% step {budget_range.get('step', '?')}%"
        if budget_range
        else "Unavailable"
    )
    return [
        ("Evaluation split", str(summary.get("evaluation_split", "Unavailable")), "Formal research evaluation split."),
        ("Test batches", _format_count(summary.get("test_batch_count")), "Frozen test-set size."),
        ("Counterfeit test batches", _format_count(summary.get("test_counterfeit_count")), "Aggregate post-hoc count."),
        ("Budget range", range_text, "Evaluated inspection percentages."),
        ("Best strategy", str(summary.get("best_strategy", "Unavailable")), "Descriptive, not a model change."),
        ("Default operational budget", str(default_budget), "Rows marked in the operational plan."),
        ("Equal inspection cost", "Yes", "Every batch is treated as unit cost."),
        ("Frozen models", _yes_no(not normalize_bool(quality.get("models_retrained", False))), "Models retrained: No."),
        ("Thresholds changed", _yes_no(normalize_bool(quality.get("thresholds_changed", False))), "Expected value: No."),
        ("Labels post-hoc only", _yes_no(normalize_bool(quality.get("labels_used_only_for_evaluation", True))), "Labels not used in operational ranking."),
    ]


def _render_graphsage_kpis(st: Any, metrics: dict[str, Any], display_format: str) -> None:
    cards = [
        ("Interception at 1%", format_metric(metrics.get("interception_at_1_percent"), display_format), "Frozen test-set evaluation."),
        ("Interception at 5%", format_metric(metrics.get("interception_at_5_percent"), display_format), "Limited-budget operating point."),
        ("Interception at 10%", format_metric(metrics.get("interception_at_10_percent"), display_format), "Expanded inspection capacity."),
        ("Normalized AUC", format_metric(metrics.get("normalized_interception_auc"), display_format), "Area under evaluated budget curve."),
        ("Budget for 50%", format_nullable_budget(metrics.get("budget_to_50_percent_interception")), "Smallest budget reaching target."),
        ("Budget for 80%", format_nullable_budget(metrics.get("budget_to_80_percent_interception")), "Smallest budget reaching target."),
        ("Budget for 100%", format_nullable_budget(metrics.get("budget_to_100_percent_interception")), "Smallest budget reaching target."),
    ]
    _render_card_rows(cards, 4)


def _render_selected_budget_cards(st: Any, selected_rows: pd.DataFrame, display_format: str) -> None:
    if selected_rows.empty:
        st.info("No selected-budget rows are available.")
        return
    st.caption("Frozen test-set evaluation")
    for _, row in selected_rows.iterrows():
        with st.expander(str(row["strategy"]), expanded=row["strategy"] == "GraphSAGE"):
            _render_card_rows(
                [
                    ("Inspection count", _format_count(row.get("budget_count")), "Batches inspected at this budget."),
                    ("Interception rate", format_metric(row.get("interception_rate"), display_format), "Share of counterfeit test batches intercepted."),
                    ("Intercepted count", _format_count(row.get("intercepted_counterfeit_count")), "Aggregate post-hoc count."),
                    ("Precision@k", format_metric(row.get("precision_at_k"), display_format), "Counterfeit share among inspected rows."),
                    ("False inspections", _format_count(row.get("false_inspection_count")), "Selected rows not intercepted counterfeits."),
                    ("Lift vs random", _format_score(row.get("lift_vs_random")), "Relative to expected random at same budget."),
                ],
                3,
            )


def _render_improvement_cards(st: Any, summary_df: pd.DataFrame) -> None:
    if summary_df.empty:
        return
    metrics = ["normalized_interception_auc", "interception_at_5_percent", "interception_at_10_percent"]
    baseline_names = ["Random Expected", "FIFO", "LightGBM"]
    rows = []
    graph_row = summary_df[summary_df["strategy"] == "GraphSAGE"]
    if graph_row.empty:
        return
    graph_row = graph_row.iloc[0]
    for baseline in baseline_names:
        base_rows = summary_df[summary_df["strategy"] == baseline]
        if base_rows.empty:
            continue
        base = base_rows.iloc[0]
        for metric in metrics:
            if metric in summary_df.columns:
                diff = _to_float(graph_row.get(metric))
                base_value = _to_float(base.get(metric))
                if diff is not None and base_value is not None:
                    rows.append((baseline, metric, diff - base_value))
    cards = []
    for baseline, metric, diff in rows:
        label = metric.replace("_", " ").replace("percent", "%").title()
        caption = "GraphSAGE and LightGBM performed similarly here." if baseline == "LightGBM" and abs(diff) < 0.01 else "Absolute GraphSAGE improvement."
        cards.append((f"vs {baseline}: {label}", f"{diff:.4f}", caption))
    _render_card_rows(cards[:6], 3)


def _render_operational_kpis(st: Any, kpis: dict[str, Any]) -> None:
    cards = [
        ("Selected batches", str(kpis["selected_batches"]), "Current operational plan size."),
        ("Mean selected risk", _format_score(kpis["mean_selected_risk_score"]), "Average selected GraphSAGE score."),
        ("Minimum selected risk", _format_score(kpis["minimum_selected_risk_score"]), "Current risk cutoff."),
        ("Maximum selected risk", _format_score(kpis["maximum_selected_risk_score"]), "Highest selected risk."),
        ("Model-flagged share", format_metric(kpis["model_flagged_share"], "Percentage"), "Selected rows with model flag."),
        ("Critical-risk share", format_metric(kpis["critical_risk_share"], "Percentage"), "Selected rows in Critical band."),
        ("Highest rank included", _format_count(kpis["highest_inspection_rank_included"]), "Largest global inspection rank selected."),
        ("Estimated workload", f"{kpis['workload_hours']:.2f} h", "Planning estimate — not measured operational time."),
    ]
    _render_card_rows(cards, 4)


def _render_scenario_recommendations(st: Any, curve_df: pd.DataFrame, selected_budgets: list[int]) -> None:
    cards = [
        ("GraphSAGE budget for 50%", format_nullable_budget(smallest_budget_reaching(curve_df, "GraphSAGE", 0.5)), "Under this synthetic frozen test evaluation."),
        ("GraphSAGE budget for 80%", format_nullable_budget(smallest_budget_reaching(curve_df, "GraphSAGE", 0.8)), "Under this synthetic frozen test evaluation."),
        ("GraphSAGE budget for 100%", format_nullable_budget(smallest_budget_reaching(curve_df, "GraphSAGE", 1.0)), "Under this synthetic frozen test evaluation."),
    ]
    scenario_rows = curve_df[curve_df["budget_percentage"].isin(selected_budgets)]
    if "precision_at_k" in scenario_rows.columns and not scenario_rows.empty:
        best = scenario_rows.sort_values(["precision_at_k", "budget_percentage"], ascending=[False, True]).iloc[0]
        cards.append(("Highest selected precision", f"{best['strategy']} at {best['budget_percentage']:.0f}%", f"Precision@k {float(best['precision_at_k']):.4f}."))
    for budget in selected_budgets[:3]:
        state = compare_graphsage_lightgbm_at_budget(curve_df, budget)
        text = {
            "equals": "GraphSAGE and LightGBM performed similarly at this budget.",
            "exceeds": "GraphSAGE exceeded LightGBM at this budget.",
            "trails": "GraphSAGE trailed LightGBM at this budget.",
        }.get(state, "GraphSAGE versus LightGBM comparison unavailable.")
        cards.append((f"GraphSAGE vs LightGBM at {budget}%", state.title(), text))
    _render_card_rows(cards, 3)


def _render_insights(st: Any, insights: list[str]) -> None:
    columns = st.columns(2)
    for index, insight in enumerate(insights):
        with columns[index % 2]:
            _render_card(st, "Artifact-derived interpretation", "", insight)


def _render_limitations(st: Any) -> None:
    limitations = [
        "Synthetic benchmark.",
        "Single prototype seed.",
        "Only 20 counterfeit test batches.",
        "Inspection costs are assumed equal for every batch.",
        "Random strategy is analytical expected performance.",
        "Multi-seed evaluation remains for the paper phase.",
        "Operational plan does not reveal actual outcomes.",
    ]
    st.markdown('<div class="pg-section-title">Limitations</div>', unsafe_allow_html=True)
    st.markdown("<div class='pg-card'><ul>" + "".join(f"<li>{escape(item)}</li>" for item in limitations) + "</ul></div>", unsafe_allow_html=True)


def _interception_curve_figure(curve_df: pd.DataFrame, selected_budget: int | float) -> Any:
    if not PLOTLY_AVAILABLE or curve_df.empty:
        return None
    fig = px.line(
        curve_df,
        x="budget_percentage",
        y="interception_rate",
        color="strategy",
        markers=True,
        color_discrete_map=STRATEGY_COLORS,
        hover_data={
            "budget_percentage": ":.0f",
            "budget_count": ":.0f",
            "interception_rate": ":.4f",
            "intercepted_counterfeit_count": ":.2f" if "intercepted_counterfeit_count" in curve_df.columns else False,
            "missed_counterfeit_count": ":.2f" if "missed_counterfeit_count" in curve_df.columns else False,
            "precision_at_k": ":.4f" if "precision_at_k" in curve_df.columns else False,
            "false_inspection_count": ":.2f" if "false_inspection_count" in curve_df.columns else False,
            "lift_vs_random": ":.4f" if "lift_vs_random" in curve_df.columns else False,
        },
        labels={"budget_percentage": "Inspection budget (%)", "interception_rate": "Counterfeit batches intercepted (%)", "strategy": "Strategy"},
    )
    fig.add_vline(x=selected_budget, line_dash="dash", line_color="#f59e0b")
    fig.update_layout(yaxis={"range": [0, 1], "tickformat": ".0%"})
    _style_figure(fig, "Interception-Budget Curve", x_title="Inspection budget (%)", y_title="Counterfeit batches intercepted")
    return fig


def _auc_figure(summary_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or summary_df.empty:
        return None
    fig = px.bar(
        summary_df,
        x="strategy",
        y="normalized_interception_auc",
        color="strategy",
        color_discrete_map=STRATEGY_COLORS,
        labels={"strategy": "Strategy", "normalized_interception_auc": "Normalized AUC"},
        hover_data={"normalized_interception_auc": ":.4f"},
    )
    fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, "Normalized Interception AUC", y_title="Normalized AUC")
    return fig


def _key_budget_figure(summary_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or summary_df.empty:
        return None
    value_vars = [column for column in KEY_BUDGET_COLUMNS if column in summary_df.columns]
    if not value_vars:
        return None
    long_df = summary_df.melt(id_vars=["strategy"], value_vars=value_vars, var_name="budget", value_name="interception_rate")
    long_df["budget"] = long_df["budget"].str.extract(r"(\d+)").astype(int).astype(str) + "%"
    fig = px.bar(
        long_df,
        x="budget",
        y="interception_rate",
        color="strategy",
        barmode="group",
        color_discrete_map=STRATEGY_COLORS,
        hover_data={"interception_rate": ":.4f"},
        labels={"budget": "Budget", "interception_rate": "Interception rate", "strategy": "Strategy"},
    )
    fig.update_layout(yaxis={"range": [0, 1], "tickformat": ".0%"})
    _style_figure(fig, "Key-Budget Interception")
    return fig


def _ranked_risk_figure(eligible_df: pd.DataFrame, selected_df: pd.DataFrame, effective_count: int, threshold: float | None) -> Any:
    if not PLOTLY_AVAILABLE or eligible_df.empty:
        return None
    chart_df = eligible_df.copy()
    selected_ids = set(selected_df["batch_id"].astype(str))
    chart_df["selected"] = chart_df["batch_id"].astype(str).isin(selected_ids)
    fig = px.line(
        chart_df,
        x="inspection_rank",
        y="gnn_risk_score",
        color="selected",
        color_discrete_map={True: "#2dd4bf", False: "#64748b"},
        hover_data={"batch_id": True, "inspection_rank": True, "gnn_risk_score": ":.4f", "split": True, "gnn_prediction": True, "selected": True},
        labels={"inspection_rank": "Inspection rank", "gnn_risk_score": "GraphSAGE risk score", "selected": "Selected"},
    )
    if effective_count:
        cutoff = selected_df["inspection_rank"].max() if not selected_df.empty else effective_count
        fig.add_vline(x=cutoff, line_dash="dash", line_color="#f59e0b")
    if threshold is not None:
        fig.add_hline(y=threshold, line_dash="dot", line_color="#2dd4bf")
    fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, "Ranked Risk and Budget Cutoff", x_title="Inspection rank", y_title="GraphSAGE risk score")
    return fig


def _composition_figure(df: pd.DataFrame, column: str, title: str) -> Any:
    if not PLOTLY_AVAILABLE or df.empty or column not in df.columns:
        return None
    counts = df[column].astype(str).value_counts().reset_index()
    counts.columns = [column, "count"]
    fig = px.bar(counts, x=column, y="count", labels={column: "", "count": "Selected batches"}, hover_data={"count": True})
    fig.update_traces(marker_color="#2dd4bf")
    _style_figure(fig, title, y_title="Selected batches")
    return fig


def _cumulative_risk_figure(df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or df.empty:
        return None
    chart_df = df.sort_values("inspection_rank").copy()
    chart_df["selected_order"] = range(1, len(chart_df) + 1)
    chart_df["cumulative_mean_risk"] = chart_df["gnn_risk_score"].expanding().mean()
    fig = px.line(
        chart_df,
        x="selected_order",
        y="cumulative_mean_risk",
        hover_data={"batch_id": True, "inspection_rank": True, "gnn_risk_score": ":.4f"},
        labels={"selected_order": "Inspection order", "cumulative_mean_risk": "Cumulative mean risk"},
    )
    fig.update_traces(line_color="#2dd4bf")
    fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, "Cumulative Risk-Priority Concentration", x_title="Inspection order", y_title="Cumulative mean risk")
    return fig


def _scenario_heatmap_figure(scenario_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or scenario_df.empty:
        return None
    pivot = scenario_df.pivot_table(index="strategy", columns="budget_percentage", values="interception_rate", aggfunc="first")
    pivot = pivot.reindex([strategy for strategy in STRATEGY_ORDER if strategy in pivot.index])
    fig = go.Figure(
        data=[
            go.Heatmap(
                z=pivot.values,
                x=[f"{int(col)}%" for col in pivot.columns],
                y=pivot.index,
                colorscale=[[0, "#0f172a"], [1, "#2dd4bf"]],
                hovertemplate="Strategy: %{y}<br>Budget: %{x}<br>Interception: %{z:.4f}<extra></extra>",
            )
        ]
    )
    _style_figure(fig, "Scenario Interception Matrix")
    return fig


def _precision_budget_figure(scenario_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or scenario_df.empty or "precision_at_k" not in scenario_df.columns:
        return None
    fig = px.line(
        scenario_df,
        x="budget_percentage",
        y="precision_at_k",
        color="strategy",
        markers=True,
        color_discrete_map=STRATEGY_COLORS,
        labels={"budget_percentage": "Budget (%)", "precision_at_k": "Precision@k", "strategy": "Strategy"},
        hover_data={"budget_count": ":.0f", "precision_at_k": ":.4f"},
    )
    fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, "Precision Versus Budget")
    return fig


def _false_inspection_figure(scenario_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or scenario_df.empty or "false_inspection_count" not in scenario_df.columns:
        return None
    fig = px.line(
        scenario_df,
        x="budget_percentage",
        y="false_inspection_count",
        color="strategy",
        markers=True,
        color_discrete_map=STRATEGY_COLORS,
        labels={"budget_percentage": "Budget (%)", "false_inspection_count": "False inspection count", "strategy": "Strategy"},
        hover_data={"budget_count": ":.0f", "false_inspection_count": ":.2f"},
    )
    _style_figure(fig, "False-Inspection Trade-Off")
    return fig


def _interception_false_map_figure(scenario_df: pd.DataFrame) -> Any:
    if not PLOTLY_AVAILABLE or scenario_df.empty or "false_inspection_count" not in scenario_df.columns:
        return None
    fig = px.scatter(
        scenario_df,
        x="false_inspection_count",
        y="interception_rate",
        size="budget_percentage",
        color="strategy",
        color_discrete_map=STRATEGY_COLORS,
        hover_data={"budget_percentage": ":.0f", "budget_count": ":.0f", "precision_at_k": ":.4f" if "precision_at_k" in scenario_df.columns else False},
        labels={"false_inspection_count": "False inspections", "interception_rate": "Interception rate", "strategy": "Strategy"},
    )
    fig.update_layout(yaxis={"range": [0, 1]})
    _style_figure(fig, "Interception Versus False-Inspection Map")
    return fig


def _format_summary_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    display = summary_df.copy()
    rename = {
        "strategy": "Strategy",
        "partial_interception_auc": "Partial AUC",
        "normalized_interception_auc": "Normalized AUC",
        "interception_at_1_percent": "Interception @ 1%",
        "interception_at_5_percent": "Interception @ 5%",
        "interception_at_10_percent": "Interception @ 10%",
        "interception_at_20_percent": "Interception @ 20%",
        "interception_at_30_percent": "Interception @ 30%",
        "budget_to_50_percent_interception": "Budget to 50%",
        "budget_to_80_percent_interception": "Budget to 80%",
        "budget_to_100_percent_interception": "Budget to 100%",
    }
    display = display.rename(columns=rename)
    return display


def _strategy_summary_from_json(summary: dict[str, Any], strategy: str) -> dict[str, Any]:
    strategies = summary.get("strategies", {}) if isinstance(summary.get("strategies"), dict) else {}
    return strategies.get(normalize_strategy_name(strategy), {}) if isinstance(strategies.get(normalize_strategy_name(strategy), {}), dict) else {}


def _default_budget(summary: dict[str, Any], plan_df: pd.DataFrame) -> int:
    value = _to_float(summary.get("default_inspection_budget"))
    if value is not None and value > 0:
        return int(value)
    if not plan_df.empty and "selected_under_default_budget" in plan_df.columns:
        count = int(plan_df["selected_under_default_budget"].sum())
        if count > 0:
            return count
    return 50


def _ensure_planner_defaults(st: Any, summary: dict[str, Any], plan_df: pd.DataFrame) -> None:
    defaults = {
        "optimizer_budget_mode": "Inspection count",
        "optimizer_split_filter": "All",
        "optimizer_batch_search": "",
        "optimizer_model_flag_filter": "All batches",
        "optimizer_risk_bands": RISK_BAND_ORDER.copy(),
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _reset_planner_state(st: Any) -> None:
    for key in [
        "optimizer_budget_mode",
        "optimizer_budget_count",
        "optimizer_budget_percent",
        "optimizer_split_filter",
        "optimizer_batch_search",
        "optimizer_min_score",
        "optimizer_model_flag_filter",
        "optimizer_risk_bands",
        "optimizer_minutes",
    ]:
        st.session_state.pop(key, None)


def _render_chart_or_empty(st: Any, fig: Any, df: pd.DataFrame, name: str) -> None:
    if fig is not None:
        st.plotly_chart(fig, width="stretch")
    elif df.empty:
        st.info(f"No rows available for {name}.")
    else:
        st.warning(f"{name.title()} chart is unavailable.")


def _render_card_rows(cards: list[tuple[str, str, str]], columns_per_row: int) -> None:
    import streamlit as st

    if not cards:
        return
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


def _safe_mean(df: pd.DataFrame, column: str) -> float | None:
    if df.empty or column not in df.columns:
        return None
    return float(pd.to_numeric(df[column], errors="coerce").mean())


def _strategy_order_index(value: Any) -> int:
    strategy = normalize_strategy_name(value)
    return STRATEGY_ORDER.index(strategy) if strategy in STRATEGY_ORDER else 999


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


def _format_score(value: Any) -> str:
    numeric = _to_float(value)
    return "Unavailable" if numeric is None else f"{numeric:.4f}"


def _format_count(value: Any) -> str:
    numeric = _to_float(value)
    return "Unavailable" if numeric is None else str(int(round(numeric)))


def _yes_no(value: Any) -> str:
    return "Yes" if normalize_bool(value) else "No"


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
