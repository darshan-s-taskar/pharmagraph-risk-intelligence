"""Tests for the Inspection Optimizer dashboard view."""

from __future__ import annotations

import importlib

import pandas as pd
import pytest

from dashboard.views.inspection_optimizer import (
    FORBIDDEN_COLUMNS,
    assign_risk_band,
    budget_count_from_count,
    budget_count_from_percentage,
    build_planning_manifest,
    build_scenario_export,
    calculate_effective_budget,
    calculate_portfolio_kpis,
    calculate_selected_risk_threshold,
    check_forbidden_columns,
    compare_graphsage_lightgbm_at_budget,
    estimate_workload_hours,
    filter_operational_plan,
    filter_scenarios,
    format_nullable_budget,
    nearest_available_budget,
    normalize_bool,
    normalize_strategy_name,
    safe_export_inspection_plan,
    select_top_k_operational,
    selected_budget_metrics,
    smallest_budget_reaching,
    validate_inspection_plan,
    validate_interception_curve,
    validate_optimization_summary,
    validate_strategy_summary,
)


def _optimization_summary() -> dict:
    return {
        "strategies": {
            "GraphSAGE": {
                "normalized_interception_auc": 0.90,
                "interception_at_5_percent": 0.80,
                "budget_to_50_percent_interception": 3.0,
            }
        },
        "best_strategy": "GraphSAGE",
        "test_batch_count": 400,
        "test_counterfeit_count": 20,
        "budget_range_percent": {"start": 1, "stop": 30, "step": 1},
    }


def _curve() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"strategy": "graphsage", "budget_percentage": 1, "budget_count": 4, "interception_rate": 0.20, "precision_at_k": 1.0, "false_inspection_count": 0, "lift_vs_random": 20.0},
            {"strategy": "LightGBM", "budget_percentage": 1, "budget_count": 4, "interception_rate": 0.20, "precision_at_k": 1.0, "false_inspection_count": 0, "lift_vs_random": 20.0},
            {"strategy": "FIFO", "budget_percentage": 1, "budget_count": 4, "interception_rate": 0.00, "precision_at_k": 0.0, "false_inspection_count": 4, "lift_vs_random": 0.0},
            {"strategy": "Random Expected", "budget_percentage": 1, "budget_count": 4, "interception_rate": 0.01, "precision_at_k": 0.05, "false_inspection_count": 3.8, "lift_vs_random": 1.0},
            {"strategy": "GraphSAGE", "budget_percentage": 5, "budget_count": 20, "interception_rate": 0.85, "precision_at_k": 0.85, "false_inspection_count": 3, "lift_vs_random": 17.0},
            {"strategy": "LightGBM", "budget_percentage": 5, "budget_count": 20, "interception_rate": 0.80, "precision_at_k": 0.80, "false_inspection_count": 4, "lift_vs_random": 16.0},
            {"strategy": "FIFO", "budget_percentage": 5, "budget_count": 20, "interception_rate": 0.05, "precision_at_k": 0.05, "false_inspection_count": 19, "lift_vs_random": 1.0},
            {"strategy": "Random Expected", "budget_percentage": 5, "budget_count": 20, "interception_rate": 0.05, "precision_at_k": 0.05, "false_inspection_count": 19, "lift_vs_random": 1.0},
            {"strategy": "GraphSAGE", "budget_percentage": 10, "budget_count": 40, "interception_rate": 1.00, "precision_at_k": 0.50, "false_inspection_count": 20, "lift_vs_random": 10.0},
            {"strategy": "LightGBM", "budget_percentage": 10, "budget_count": 40, "interception_rate": 1.00, "precision_at_k": 0.50, "false_inspection_count": 20, "lift_vs_random": 10.0},
            {"strategy": "FIFO", "budget_percentage": 10, "budget_count": 40, "interception_rate": 0.10, "precision_at_k": 0.05, "false_inspection_count": 38, "lift_vs_random": 1.0},
            {"strategy": "Random Expected", "budget_percentage": 10, "budget_count": 40, "interception_rate": 0.10, "precision_at_k": 0.05, "false_inspection_count": 38, "lift_vs_random": 1.0},
        ]
    )


def _summary_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"strategy": "GraphSAGE", "partial_interception_auc": 0.27, "normalized_interception_auc": 0.93, "interception_at_1_percent": 0.2, "interception_at_5_percent": 0.85, "interception_at_10_percent": 1.0, "budget_to_50_percent_interception": 3.0, "budget_to_80_percent_interception": 4.0, "budget_to_100_percent_interception": 9.0},
            {"strategy": "LightGBM", "partial_interception_auc": 0.26, "normalized_interception_auc": 0.92, "interception_at_1_percent": 0.2, "interception_at_5_percent": 0.80, "interception_at_10_percent": 1.0, "budget_to_50_percent_interception": 3.0, "budget_to_80_percent_interception": 5.0, "budget_to_100_percent_interception": 8.0},
            {"strategy": "FIFO", "partial_interception_auc": 0.05, "normalized_interception_auc": 0.16, "interception_at_1_percent": 0.0, "interception_at_5_percent": 0.05, "interception_at_10_percent": 0.1},
        ]
    )


def _plan() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"inspection_rank": 3, "batch_id": "B003", "split": "test", "gnn_risk_score": 0.92, "gnn_prediction": 1, "selected_under_default_budget": True},
            {"inspection_rank": 1, "batch_id": "B001", "split": "train", "gnn_risk_score": 0.99, "gnn_prediction": "true", "selected_under_default_budget": True},
            {"inspection_rank": 2, "batch_id": "B002", "split": "val", "gnn_risk_score": 0.75, "gnn_prediction": 1, "selected_under_default_budget": False},
            {"inspection_rank": 5, "batch_id": "B005", "split": "test", "gnn_risk_score": 0.20, "gnn_prediction": 0, "selected_under_default_budget": False},
            {"inspection_rank": 4, "batch_id": "B004", "split": "test", "gnn_risk_score": 0.45, "gnn_prediction": 0, "selected_under_default_budget": False},
        ]
    )


def test_optimization_json_validation() -> None:
    assert validate_optimization_summary(_optimization_summary()) == []


def test_missing_required_optimization_sections() -> None:
    summary = _optimization_summary()
    del summary["strategies"]
    assert "strategies" in validate_optimization_summary(summary)


def test_interception_curve_required_columns() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_interception_curve(_curve().drop(columns=["interception_rate"]))


def test_invalid_budget_rejection() -> None:
    df = _curve()
    df.loc[0, "budget_percentage"] = 0
    with pytest.raises(ValueError, match="positive"):
        validate_interception_curve(df)


def test_invalid_interception_rate_rejection() -> None:
    df = _curve()
    df.loc[0, "interception_rate"] = 1.2
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate_interception_curve(df)


def test_duplicate_curve_row_handling() -> None:
    df = pd.concat([_curve(), _curve().head(1)], ignore_index=True)
    prepared = validate_interception_curve(df)
    assert len(prepared) == len(_curve())


def test_strategy_normalization() -> None:
    assert normalize_strategy_name("random_expected") == "Random Expected"
    assert normalize_strategy_name("graphsage") == "GraphSAGE"


def test_strategy_summary_validation() -> None:
    prepared = validate_strategy_summary(_summary_table())
    assert prepared.iloc[0]["strategy"] == "GraphSAGE"


def test_inspection_plan_required_columns() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_inspection_plan(_plan().drop(columns=["inspection_rank"]))


def test_invalid_risk_score_rejection() -> None:
    df = _plan()
    df.loc[0, "gnn_risk_score"] = 2.0
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate_inspection_plan(df)


def test_invalid_inspection_rank_rejection() -> None:
    df = _plan()
    df.loc[0, "inspection_rank"] = 0
    with pytest.raises(ValueError, match="positive numeric"):
        validate_inspection_plan(df)


def test_duplicate_batch_handling() -> None:
    df = pd.concat([_plan(), _plan().head(1)], ignore_index=True)
    prepared = validate_inspection_plan(df)
    assert prepared["batch_id"].is_unique
    assert len(prepared) == len(_plan())


def test_forbidden_column_rejection() -> None:
    df = _plan()
    df["y_true"] = 1
    with pytest.raises(ValueError, match="forbidden columns"):
        check_forbidden_columns(df, "inspection plan")


@pytest.mark.parametrize("value", [1, "1", "true", "yes", True, "selected"])
def test_boolean_flag_normalization_true(value) -> None:
    assert normalize_bool(value) is True


@pytest.mark.parametrize("value", [0, "0", "false", "no", False])
def test_boolean_flag_normalization_false(value) -> None:
    assert normalize_bool(value) is False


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


def test_split_filtering() -> None:
    plan = validate_inspection_plan(_plan())
    filtered = filter_operational_plan(plan, split_filter="test")
    assert set(filtered["split"]) == {"test"}


def test_batch_search_filtering() -> None:
    plan = validate_inspection_plan(_plan())
    filtered = filter_operational_plan(plan, batch_search="003")
    assert filtered["batch_id"].tolist() == ["B003"]


def test_risk_filtering() -> None:
    plan = validate_inspection_plan(_plan())
    filtered = filter_operational_plan(plan, min_score=0.90)
    assert set(filtered["batch_id"]) == {"B001", "B003"}


def test_model_flag_filtering() -> None:
    plan = validate_inspection_plan(_plan())
    filtered = filter_operational_plan(plan, model_flag_filter="Model flagged")
    assert filtered["gnn_prediction"].all()


def test_risk_band_filtering() -> None:
    plan = validate_inspection_plan(_plan())
    filtered = filter_operational_plan(plan, risk_bands=["Low"])
    assert filtered["batch_id"].tolist() == ["B005"]


def test_empty_planner_result() -> None:
    plan = validate_inspection_plan(_plan())
    filtered = filter_operational_plan(plan, batch_search="missing")
    assert filtered.empty


def test_count_mode_budget_conversion() -> None:
    assert budget_count_from_count(20, 5) == 5
    assert budget_count_from_count(0, 5) == 1


def test_percentage_mode_budget_conversion() -> None:
    assert budget_count_from_percentage(5, 400) == 20
    assert budget_count_from_percentage(1, 3) == 1


def test_top_k_selection() -> None:
    plan = validate_inspection_plan(_plan())
    selected = select_top_k_operational(plan, 2)
    assert selected["batch_id"].tolist() == ["B001", "B002"]


def test_budget_exceeding_eligible_rows() -> None:
    assert calculate_effective_budget(10, 3) == 3


def test_effective_selected_count() -> None:
    assert calculate_effective_budget(2, 5) == 2


def test_risk_threshold_calculation() -> None:
    plan = validate_inspection_plan(_plan())
    selected = select_top_k_operational(plan, 3)
    assert calculate_selected_risk_threshold(selected) == 0.75


def test_portfolio_kpi_calculation() -> None:
    plan = validate_inspection_plan(_plan())
    selected = select_top_k_operational(plan, 3)
    kpis = calculate_portfolio_kpis(selected, eligible_count=5, full_count=5, minutes_per_review=30)
    assert kpis["selected_batches"] == 3
    assert round(kpis["model_flagged_share"], 4) == 1.0
    assert round(kpis["critical_risk_share"], 4) == pytest.approx(2 / 3, rel=1e-4)
    assert kpis["highest_inspection_rank_included"] == 3


def test_workload_estimate() -> None:
    assert estimate_workload_hours(4, 30) == 2.0


def test_selected_budget_metric_extraction() -> None:
    curve = validate_interception_curve(_curve())
    rows = selected_budget_metrics(curve, 5)
    assert set(rows["strategy"]) == {"GraphSAGE", "LightGBM", "FIFO", "Random Expected"}


def test_nearest_available_budget_handling() -> None:
    curve = validate_interception_curve(_curve())
    assert nearest_available_budget(curve, 4) == 5.0


def test_smallest_50_target_budget() -> None:
    curve = validate_interception_curve(_curve())
    assert smallest_budget_reaching(curve, "GraphSAGE", 0.5) == 5.0


def test_smallest_80_target_budget() -> None:
    curve = validate_interception_curve(_curve())
    assert smallest_budget_reaching(curve, "GraphSAGE", 0.8) == 5.0


def test_smallest_100_target_budget() -> None:
    curve = validate_interception_curve(_curve())
    assert smallest_budget_reaching(curve, "GraphSAGE", 1.0) == 10.0


def test_unreached_target_handling() -> None:
    curve = validate_interception_curve(_curve())
    assert smallest_budget_reaching(curve, "FIFO", 0.5) is None
    assert format_nullable_budget(None) == "Not reached"


def test_graphsage_equals_lightgbm_state() -> None:
    curve = validate_interception_curve(_curve())
    assert compare_graphsage_lightgbm_at_budget(curve, 10) == "equals"


def test_graphsage_exceeds_lightgbm_state() -> None:
    curve = validate_interception_curve(_curve())
    assert compare_graphsage_lightgbm_at_budget(curve, 5) == "exceeds"


def test_graphsage_trails_lightgbm_state() -> None:
    curve = _curve()
    curve.loc[(curve["strategy"] == "GraphSAGE") & (curve["budget_percentage"] == 5), "interception_rate"] = 0.70
    prepared = validate_interception_curve(curve)
    assert compare_graphsage_lightgbm_at_budget(prepared, 5) == "trails"


def test_safe_inspection_plan_export() -> None:
    plan = validate_inspection_plan(_plan())
    selected = select_top_k_operational(plan, 2)
    export = safe_export_inspection_plan(selected)
    assert not FORBIDDEN_COLUMNS.intersection(export.columns)
    assert set(selected["batch_id"]).issubset(set(export["batch_id"]))


def test_safe_planning_json_manifest() -> None:
    manifest = build_planning_manifest(
        "Inspection count",
        2,
        2,
        {"split": "All", "true_source_node_id": "secret"},
        0.75,
        {"selected_batches": 2, "batch_authenticity": "secret"},
        ["B001", "B002"],
        timestamp="2026-01-01T00:00:00+00:00",
    )
    manifest_text = str(manifest)
    assert "true_source_node_id" not in manifest_text
    assert "batch_authenticity" not in manifest_text
    assert manifest["effective_selected_count"] == 2


def test_safe_aggregate_scenario_export() -> None:
    curve = validate_interception_curve(_curve())
    scenario = filter_scenarios(curve, [1, 5], ["GraphSAGE", "FIFO"])
    export = build_scenario_export(scenario)
    assert set(export["strategy"]) == {"GraphSAGE", "FIFO"}
    assert "y_true" not in export.columns


def test_forbidden_fields_absent_from_every_export() -> None:
    plan = validate_inspection_plan(_plan())
    export = safe_export_inspection_plan(select_top_k_operational(plan, 2))
    scenario_export = build_scenario_export(filter_scenarios(validate_interception_curve(_curve()), [1], ["GraphSAGE"]))
    assert not FORBIDDEN_COLUMNS.intersection(export.columns)
    assert not FORBIDDEN_COLUMNS.intersection(scenario_export.columns)


def test_app_navigation_imports_inspection_optimizer_renderer() -> None:
    app = importlib.import_module("dashboard.app")
    assert app.render_inspection_optimizer.__module__ == "dashboard.views.inspection_optimizer"
