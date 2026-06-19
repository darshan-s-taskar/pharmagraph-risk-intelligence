"""Tests for Executive Overview data shaping helpers."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from dashboard.views.executive_overview import (
    PLOTLY_AVAILABLE,
    build_interception_figure,
    build_localization_figure,
    build_model_comparison_dataframe,
    build_model_comparison_figure,
    build_model_table,
    build_operational_findings,
    calculate_pipeline_status,
    extract_kpis,
    format_metric,
    prepare_inspection_curve,
    prepare_localization_metrics,
)


def _sample_data() -> dict:
    comparison_table = pd.DataFrame(
        [
            {"model": "Rules Only", "precision": 0.5, "recall": 0.4, "f1": 0.4444, "pr_auc": 0.45},
            {"model": "Random Forest", "precision": 0.7, "recall": 0.6, "f1": 0.6462, "pr_auc": 0.70},
            {"model": "LightGBM", "precision": 0.8, "recall": 0.75, "f1": 0.7742, "pr_auc": 0.82},
            {"model": "GraphSAGE", "precision": 0.8571, "recall": 0.9, "f1": 0.8780, "pr_auc": 0.91},
            {"model": "Majority", "precision": 0.0, "recall": 0.0, "f1": 0.0, "pr_auc": 0.05},
        ]
    )
    interception_curve = pd.DataFrame(
        [
            {"strategy": "GraphSAGE", "budget_percentage": 1, "interception_rate": 0.20},
            {"strategy": "LightGBM", "budget_percentage": 1, "interception_rate": 0.10},
            {"strategy": "FIFO", "budget_percentage": 1, "interception_rate": 0.00},
            {"strategy": "Random Expected", "budget_percentage": 1, "interception_rate": 0.01},
            {"strategy": "GraphSAGE", "budget_percentage": 5, "interception_rate": 0.75},
            {"strategy": "LightGBM", "budget_percentage": 5, "interception_rate": 0.55},
            {"strategy": "FIFO", "budget_percentage": 5, "interception_rate": 0.20},
            {"strategy": "Random Expected", "budget_percentage": 5, "interception_rate": 0.05},
        ]
    )
    artifacts = [
        {"relative_path": "data/graph_metadata.json", "exists": True},
        {"relative_path": "results/baselines.json", "exists": True},
        {"relative_path": "results/gnn_sage.json", "exists": True},
        {"relative_path": "results/localization.json", "exists": True},
        {"relative_path": "results/optimization.json", "exists": True},
        {"relative_path": "results/genai_generation.json", "exists": False},
        {"relative_path": "results/genai_eval.json", "exists": True},
    ]
    return {
        "artifacts": artifacts,
        "graphsage": {"test_metrics": {"precision": 0.8571, "recall": 0.9, "f1": 0.8780, "pr_auc": 0.91}},
        "comparison": {
            "summary": {"graphsage_improvement": {"f1_absolute": 0.1038}},
            "table": comparison_table,
        },
        "localization": {
            "test_metrics": {
                "top1_accuracy": 0.55,
                "top3_accuracy": 0.85,
                "top5_accuracy": 0.95,
                "mean_reciprocal_rank": 0.68,
            },
            "random_expected_baseline": {
                "random_top1_accuracy": 0.12,
                "random_top3_accuracy": 0.30,
                "random_top5_accuracy": 0.48,
                "random_mrr": 0.24,
            },
        },
        "optimization": {
            "strategies": {
                "GraphSAGE": {"normalized_interception_auc": 0.82, "interception_at_5_percent": 0.75},
                "LightGBM": {"normalized_interception_auc": 0.68, "interception_at_5_percent": 0.55},
                "FIFO": {"normalized_interception_auc": 0.30, "interception_at_5_percent": 0.20},
                "Random Expected": {"normalized_interception_auc": 0.15, "interception_at_5_percent": 0.05},
            },
            "graphsage_improvement": {"interception_at_5_percent_minus_random": 0.70},
            "interception_curve": interception_curve,
        },
        "genai": {
            "generation": {"report_count": 30},
            "aggregate_metrics": {
                "report_count": 30,
                "total_factual_claim_count": 180,
                "micro_factual_consistency_rate": 1.0,
                "micro_hallucination_rate": 0.0,
                "mean_citation_coverage_rate": 1.0,
            },
            "eval": {"controlled_corruption_audit": {"detection_rate": 1.0}},
        },
    }


def test_metric_formatting_decimal_percentage_and_missing() -> None:
    assert format_metric(0.87801, "Decimal") == "0.8780"
    assert format_metric(0.87801, "Percentage") == "87.80%"
    assert format_metric(None, "Decimal") == "Unavailable"
    assert format_metric(float("nan"), "Percentage") == "Unavailable"


def test_kpi_extraction_uses_loaded_values() -> None:
    kpis = extract_kpis(_sample_data(), "Decimal")

    assert len(kpis) == 6
    assert kpis[0]["display_value"] == "0.8780"
    assert kpis[2]["display_value"] == "0.1038"
    assert kpis[4]["display_value"] == "0.7500"
    assert kpis[5]["display_value"] == "1.0000"


def test_kpi_extraction_can_format_percentages() -> None:
    kpis = extract_kpis(_sample_data(), "Percentage")
    assert kpis[1]["display_value"] == "90.00%"


def test_model_comparison_dataframe_construction() -> None:
    model_df = build_model_comparison_dataframe(_sample_data())

    assert set(model_df["model"]) == {"Rules Only", "Random Forest", "LightGBM", "GraphSAGE"}
    assert set(model_df["metric"]) == {"Precision", "Recall", "F1", "PR-AUC"}
    assert len(model_df) == 16
    assert model_df["score"].between(0, 1).all()


def test_model_table_has_compact_columns() -> None:
    table = build_model_table(_sample_data())
    assert list(table.columns) == ["Model", "Precision", "Recall", "F1", "PR-AUC"]
    assert "Majority" not in set(table["Model"])


def test_inspection_curve_preparation_with_and_without_baselines() -> None:
    all_curve = prepare_inspection_curve(_sample_data(), include_baselines=True)
    graphsage_curve = prepare_inspection_curve(_sample_data(), include_baselines=False)

    assert set(all_curve["strategy"].astype(str)) == {"GraphSAGE", "LightGBM", "FIFO", "Random Expected"}
    assert set(graphsage_curve["strategy"].astype(str)) == {"GraphSAGE"}
    assert graphsage_curve["interception_rate"].between(0, 1).all()


def test_localization_metric_preparation() -> None:
    localization_df = prepare_localization_metrics(_sample_data())

    assert set(localization_df["method"]) == {"Proposed Localizer", "Expected Random Ranking"}
    assert set(localization_df["metric"]) == {"Top-1", "Top-3", "Top-5", "MRR"}
    assert localization_df["score"].between(0, 1).all()


def test_pipeline_status_calculation() -> None:
    stages = calculate_pipeline_status(_sample_data())
    status_by_stage = {record["stage"]: record["status"] for record in stages}

    assert status_by_stage["GraphSAGE"] == "Ready"
    assert status_by_stage["Grounded Reports"] == "Missing"
    assert status_by_stage["Consistency Checker"] == "Ready"


def test_missing_value_behavior_is_unavailable_or_empty() -> None:
    data = {
        "artifacts": [],
        "graphsage": {"test_metrics": {}},
        "comparison": {"summary": {}, "table": pd.DataFrame()},
        "localization": {"test_metrics": {}, "random_expected_baseline": {}},
        "optimization": {"strategies": {}, "interception_curve": pd.DataFrame()},
        "genai": {"aggregate_metrics": {}, "eval": {}, "generation": {}},
    }

    kpis = extract_kpis(data, "Decimal")
    assert all(kpi["display_value"] == "Unavailable" for kpi in kpis)
    assert build_model_comparison_dataframe(data).empty
    assert prepare_inspection_curve(data).empty
    assert prepare_localization_metrics(data).empty


def test_operational_findings_are_value_driven() -> None:
    findings = build_operational_findings(_sample_data())
    assert any("GraphSAGE has the highest loaded normalized interception AUC" in finding for finding in findings)
    assert any("GraphSAGE improves over expected random" in finding for finding in findings)


def test_plotly_figures_are_constructed_from_prepared_data() -> None:
    if not PLOTLY_AVAILABLE:
        pytest.skip("Plotly is not installed in this Python environment.")
    data = _sample_data()
    model_df = build_model_comparison_dataframe(data)
    curve_df = prepare_inspection_curve(data)
    localization_df = prepare_localization_metrics(data)

    assert build_model_comparison_figure(model_df, ["GraphSAGE"]).data
    assert build_interception_figure(curve_df).data
    assert build_localization_figure(localization_df).data


def test_all_prepared_rates_are_finite() -> None:
    data = _sample_data()
    values = [
        *build_model_comparison_dataframe(data)["score"].tolist(),
        *prepare_inspection_curve(data)["interception_rate"].tolist(),
        *prepare_localization_metrics(data)["score"].tolist(),
    ]
    assert all(math.isfinite(value) for value in values)
