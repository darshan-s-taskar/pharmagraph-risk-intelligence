"""Tests for the Risk Intelligence dashboard view."""

from __future__ import annotations

import importlib

import pandas as pd
import pytest

from dashboard.views.risk_intelligence import (
    PLOTLY_AVAILABLE,
    FORBIDDEN_COLUMNS,
    assign_risk_band,
    build_attention_queue,
    build_attention_queue_export,
    build_confusion_matrix,
    build_risk_band_figure,
    build_model_summary,
    build_risk_band_counts,
    compute_kpis,
    filter_risk_data,
    find_strongest_baseline,
    format_attention_queue,
    prepare_inspection_plan,
    prepare_model_metric_data,
    validate_inspection_plan,
)


def _inspection_plan() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "inspection_rank": 3,
                "batch_id": "B003",
                "split": "test",
                "gnn_risk_score": 0.92,
                "gnn_prediction": 1,
                "selected_under_default_budget": True,
            },
            {
                "inspection_rank": 1,
                "batch_id": "B001",
                "split": "train",
                "gnn_risk_score": 0.75,
                "gnn_prediction": 1,
                "selected_under_default_budget": True,
            },
            {
                "inspection_rank": 2,
                "batch_id": "B002",
                "split": "val",
                "gnn_risk_score": 0.55,
                "gnn_prediction": 0,
                "selected_under_default_budget": False,
            },
            {
                "inspection_rank": 5,
                "batch_id": "B005",
                "split": "test",
                "gnn_risk_score": 0.20,
                "gnn_prediction": 0,
                "selected_under_default_budget": False,
            },
            {
                "inspection_rank": 4,
                "batch_id": "B004",
                "split": "test",
                "gnn_risk_score": 0.92,
                "gnn_prediction": 1,
                "selected_under_default_budget": False,
            },
        ]
    )


def _comparison_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"model": "GraphSAGE", "precision": 0.86, "recall": 0.90, "f1": 0.88, "pr_auc": 0.95, "balanced_accuracy": 0.94, "tn": 377, "fp": 3, "fn": 2, "tp": 18},
            {"model": "Random Forest", "precision": 0.80, "recall": 0.80, "f1": 0.80, "pr_auc": 0.93, "balanced_accuracy": 0.89, "tn": 376, "fp": 4, "fn": 4, "tp": 16},
            {"model": "LightGBM", "precision": 0.76, "recall": 0.80, "f1": 0.78, "pr_auc": 0.91, "balanced_accuracy": 0.89, "tn": 375, "fp": 5, "fn": 4, "tp": 16},
            {"model": "Rules Only", "precision": 0.50, "recall": 0.30, "f1": 0.37, "pr_auc": 0.45, "balanced_accuracy": 0.65, "tn": 374, "fp": 6, "fn": 14, "tp": 6},
            {"model": "Majority", "precision": 0.00, "recall": 0.00, "f1": 0.00, "pr_auc": 0.05, "balanced_accuracy": 0.50, "tn": 380, "fp": 0, "fn": 20, "tp": 0},
        ]
    )


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.00, "Low"),
        (0.3999, "Low"),
        (0.40, "Medium"),
        (0.6999, "Medium"),
        (0.70, "High"),
        (0.8999, "High"),
        (0.90, "Critical"),
        (1.00, "Critical"),
    ],
)
def test_risk_band_assignment_boundaries(score: float, expected: str) -> None:
    assert assign_risk_band(score) == expected


def test_inspection_plan_validation_accepts_valid_data() -> None:
    validate_inspection_plan(_inspection_plan())


def test_inspection_plan_validation_rejects_missing_column() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_inspection_plan(_inspection_plan().drop(columns=["gnn_risk_score"]))


def test_inspection_plan_validation_rejects_duplicate_batch_ids() -> None:
    df = _inspection_plan()
    df.loc[1, "batch_id"] = "B003"
    with pytest.raises(ValueError, match="unique"):
        validate_inspection_plan(df)


def test_inspection_plan_validation_rejects_malformed_score() -> None:
    df = _inspection_plan()
    df["gnn_risk_score"] = df["gnn_risk_score"].astype(object)
    df.loc[0, "gnn_risk_score"] = "not-a-score"
    with pytest.raises(ValueError, match="numeric"):
        validate_inspection_plan(df)


def test_inspection_plan_validation_rejects_out_of_range_score() -> None:
    df = _inspection_plan()
    df.loc[0, "gnn_risk_score"] = 1.2
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate_inspection_plan(df)


def test_forbidden_column_rejection() -> None:
    df = _inspection_plan()
    df["y_true"] = [0, 1, 0, 0, 1]
    with pytest.raises(ValueError, match="forbidden columns"):
        validate_inspection_plan(df)


def test_filtered_kpi_calculation() -> None:
    prepared = prepare_inspection_plan(_inspection_plan())
    filtered = filter_risk_data(prepared, split_filter="All", min_score=0.70, risk_bands=["Critical", "High"])
    kpis = compute_kpis(filtered)

    assert kpis["visible_batches"] == 3
    assert kpis["model_flagged_batches"] == 3
    assert kpis["critical_risk_batches"] == 2
    assert kpis["selected_under_default_budget"] == 2
    assert round(kpis["mean_risk_score"], 4) == 0.8633


def test_split_filtering() -> None:
    prepared = prepare_inspection_plan(_inspection_plan())
    filtered = filter_risk_data(prepared, split_filter="test", min_score=0.0)
    assert set(filtered["split"]) == {"test"}
    assert len(filtered) == 3


def test_minimum_score_filtering() -> None:
    prepared = prepare_inspection_plan(_inspection_plan())
    filtered = filter_risk_data(prepared, min_score=0.90)
    assert set(filtered["batch_id"]) == {"B003", "B004"}


def test_risk_band_filtering() -> None:
    prepared = prepare_inspection_plan(_inspection_plan())
    filtered = filter_risk_data(prepared, risk_bands=["Low"])
    assert filtered["batch_id"].tolist() == ["B005"]


def test_attention_queue_ordering() -> None:
    prepared = prepare_inspection_plan(_inspection_plan())
    queue = build_attention_queue(prepared, top_n=3)
    assert queue["batch_id"].tolist() == ["B003", "B004", "B001"]


def test_attention_queue_search_and_formatting() -> None:
    prepared = prepare_inspection_plan(_inspection_plan())
    queue = build_attention_queue(prepared, top_n=25, search_text="b00")
    display = format_attention_queue(queue)
    assert len(display) == 5
    assert set(display.columns) == {"Rank", "Batch ID", "Split", "Risk Score", "Risk Band", "Model Flag", "Default Budget Selection"}
    assert display.iloc[0]["Risk Score"] == "0.9200"
    assert display.iloc[0]["Model Flag"] == "Yes"


def test_empty_filter_handling() -> None:
    prepared = prepare_inspection_plan(_inspection_plan())
    filtered = filter_risk_data(prepared, min_score=1.0, risk_bands=["Low"])
    kpis = compute_kpis(filtered)
    counts = build_risk_band_counts(filtered)
    queue = build_attention_queue(filtered)

    assert filtered.empty
    assert kpis["visible_batches"] == 0
    assert counts["count"].sum() == 0
    assert queue.empty


def test_model_metric_extraction_and_sorting() -> None:
    metric_df = prepare_model_metric_data(_comparison_table(), "F1")
    assert metric_df.iloc[0]["model"] == "GraphSAGE"
    assert metric_df.iloc[1]["model"] == "Random Forest"


def test_strongest_baseline_selection() -> None:
    metric_df = prepare_model_metric_data(_comparison_table(), "F1")
    strongest = find_strongest_baseline(metric_df)
    assert strongest == {"model": "Random Forest", "metric_value": 0.80}


def test_model_summary_calculates_improvement() -> None:
    summary = build_model_summary(_comparison_table(), "F1")
    assert summary["graphsage_value"] == 0.88
    assert summary["strongest_baseline_model"] == "Random Forest"
    assert round(summary["absolute_improvement"], 4) == 0.08


def test_confusion_matrix_construction() -> None:
    confusion = build_confusion_matrix(_comparison_table())
    assert confusion["matrix"] == [[377, 3], [2, 18]]
    assert confusion["total"] == 400
    assert confusion["false_positives"] == 3
    assert confusion["false_negatives"] == 2


def test_operational_csv_export_excludes_forbidden_columns() -> None:
    prepared = prepare_inspection_plan(_inspection_plan())
    queue = build_attention_queue(prepared, top_n=2)
    export = build_attention_queue_export(queue)
    assert not FORBIDDEN_COLUMNS.intersection(export.columns)
    assert "batch_authenticity" not in export.columns
    assert set(export.columns) == {
        "inspection_rank",
        "batch_id",
        "split",
        "gnn_risk_score",
        "risk_band",
        "gnn_prediction",
        "selected_under_default_budget",
    }


def test_risk_band_figure_constructs_when_plotly_available() -> None:
    if not PLOTLY_AVAILABLE:
        pytest.skip("Plotly is not installed in this Python environment.")
    prepared = prepare_inspection_plan(_inspection_plan())
    counts = build_risk_band_counts(prepared)
    fig = build_risk_band_figure(counts)
    assert fig is not None
    assert fig.data


def test_app_navigation_imports_risk_intelligence_renderer() -> None:
    app = importlib.import_module("dashboard.app")
    assert app.render_risk_intelligence.__module__ == "dashboard.views.risk_intelligence"
