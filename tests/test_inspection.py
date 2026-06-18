"""Tests for Day 12 inspection-budget optimization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.optimizer.inspection import (
    build_budget_schedule,
    build_expected_random_curve,
    build_operational_inspection_plan,
    build_test_evaluation_table,
    calculate_curve_summary,
    determine_best_strategy,
    evaluate_ranked_strategy,
    rank_fifo,
    rank_graphsage,
    rank_lightgbm,
    run_inspection_optimization,
    validate_inspection_inputs,
)


def _fixture_inputs() -> dict[str, pd.DataFrame]:
    batch_ids = ["B001", "B002", "B003", "B004", "B005", "B006"]
    splits = ["train", "val", "test", "test", "test", "test"]
    y_true = [0, 0, 0, 1, 0, 1]
    gnn = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "split": splits,
            "y_true": y_true,
            "gnn_probability": [0.05, 0.10, 0.95, 0.70, 0.70, 0.20],
            "gnn_prediction": [0, 0, 1, 1, 1, 0],
        }
    )
    baseline = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "split": splits,
            "y_true": y_true,
            "lightgbm_probability": [0.04, 0.10, 0.90, 0.40, 0.80, 0.30],
            "lightgbm_prediction": [0, 0, 1, 0, 1, 0],
        }
    )
    labels = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "batch_authenticity": [
                "genuine",
                "genuine",
                "genuine",
                "counterfeit",
                "genuine",
                "counterfeit",
            ],
            "true_source_node_id": ["N1"] * 6,
            "inspection_priority": ["low"] * 6,
            "attack_types": [""] * 6,
        }
    )
    events = pd.DataFrame(
        {
            "event_id": [f"E{i}" for i in range(1, 8)],
            "batch_id": ["B001", "B002", "B003", "B004", "B005", "B006", "B006"],
            "timestamp": [
                "2025-01-01T00:00:00",
                "2025-01-02T00:00:00",
                "2025-01-05T00:00:00",
                "2025-01-03T00:00:00",
                "2025-01-03T00:00:00",
                "2025-01-04T00:00:00",
                "2025-01-06T00:00:00",
            ],
        }
    )
    risk_scores = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "split": splits,
            "gnn_risk_score": [0.05, 0.10, 0.95, 0.70, 0.70, 0.20],
            "gnn_prediction": [0, 0, 1, 1, 1, 0],
        }
    )
    return {
        "gnn_predictions": gnn,
        "baseline_predictions": baseline,
        "batch_splits": pd.DataFrame({"batch_id": batch_ids, "split": splits}),
        "labels_batches": labels[["batch_id", "batch_authenticity"]],
        "events": events,
        "batch_risk_scores": risk_scores,
    }


def _test_table() -> pd.DataFrame:
    inputs = _fixture_inputs()
    validate_inspection_inputs(inputs)
    return build_test_evaluation_table(inputs)


def _config(tmp_path: Path) -> dict:
    return {
        "project": {"name": "PharmaGraph-Integrity", "seed": 42},
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "results_dir": str(tmp_path / "results"),
        },
        "optimizer": {
            "default_inspection_budget": 3,
            "evaluation_split": "test",
            "budget_percentages": {"start": 1, "stop": 30, "step": 1},
            "strategies": ["graphsage", "lightgbm", "random_expected", "fifo"],
            "key_budget_percentages": [1, 5, 10, 20, 30],
            "outputs": {
                "json": str(tmp_path / "results" / "optimization.json"),
                "markdown": str(tmp_path / "results" / "optimization.md"),
                "curve_csv": str(tmp_path / "results" / "interception_curve.csv"),
                "summary_csv": str(tmp_path / "results" / "inspection_budget_summary.csv"),
                "operational_plan": str(tmp_path / "data" / "inspection_plan.csv"),
                "figure": str(tmp_path / "results" / "figures" / "interception_curve.png"),
            },
        },
    }


def _write_fixture_files(tmp_path: Path) -> dict:
    inputs = _fixture_inputs()
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    inputs["gnn_predictions"].to_csv(results_dir / "gnn_sage_predictions.csv", index=False)
    inputs["baseline_predictions"].to_csv(results_dir / "baseline_predictions.csv", index=False)
    inputs["batch_splits"].to_csv(data_dir / "batch_splits.csv", index=False)
    inputs["labels_batches"].to_csv(data_dir / "labels_batches.csv", index=False)
    inputs["events"].to_csv(data_dir / "events.csv", index=False)
    inputs["batch_risk_scores"].to_csv(data_dir / "batch_risk_scores.csv", index=False)
    return inputs


def test_validate_inputs_rejects_duplicate_batch_ids() -> None:
    inputs = _fixture_inputs()
    inputs["gnn_predictions"] = pd.concat(
        [inputs["gnn_predictions"], inputs["gnn_predictions"].iloc[[0]]],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="duplicate batch_id"):
        validate_inspection_inputs(inputs)


def test_validate_inputs_rejects_missing_probability_columns() -> None:
    inputs = _fixture_inputs()
    inputs["gnn_predictions"] = inputs["gnn_predictions"].drop(columns=["gnn_probability"])
    with pytest.raises(ValueError, match="gnn_probability"):
        validate_inspection_inputs(inputs)

    inputs = _fixture_inputs()
    inputs["baseline_predictions"] = inputs["baseline_predictions"].drop(columns=["lightgbm_probability"])
    with pytest.raises(ValueError, match="lightgbm_probability"):
        validate_inspection_inputs(inputs)


def test_validate_inputs_rejects_bad_probabilities_split_and_truth_mismatches() -> None:
    inputs = _fixture_inputs()
    inputs["gnn_predictions"].loc[0, "gnn_probability"] = 1.2
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate_inspection_inputs(inputs)

    inputs = _fixture_inputs()
    inputs["baseline_predictions"].loc[2, "split"] = "val"
    with pytest.raises(ValueError, match="Split mismatch"):
        validate_inspection_inputs(inputs)

    inputs = _fixture_inputs()
    inputs["baseline_predictions"].loc[3, "y_true"] = 0
    with pytest.raises(ValueError, match="y_true mismatch"):
        validate_inspection_inputs(inputs)


def test_build_test_evaluation_table_uses_only_test_rows() -> None:
    table = _test_table()
    assert set(table["split"]) == {"test"}
    assert table["batch_id"].tolist() == ["B003", "B004", "B005", "B006"]


def test_budget_schedule_uses_ceil_minimum_one_and_removes_duplicates() -> None:
    current = build_budget_schedule(total_batches=400, start=1, stop=5, step=4)
    assert current.to_dict("records") == [
        {"budget_percentage": 1, "budget_count": 4},
        {"budget_percentage": 5, "budget_count": 20},
    ]

    tiny = build_budget_schedule(total_batches=4, start=1, stop=30, step=1)
    assert tiny["budget_count"].tolist() == [1, 2]
    assert tiny["budget_count"].min() == 1


def test_model_rankings_use_probability_descending_and_batch_id_ties() -> None:
    table = _test_table()
    gnn_ranked = rank_graphsage(table)
    lgbm_ranked = rank_lightgbm(table)
    assert gnn_ranked["batch_id"].tolist()[:3] == ["B003", "B004", "B005"]
    assert lgbm_ranked["batch_id"].tolist()[:3] == ["B003", "B005", "B004"]
    assert "y_true" not in gnn_ranked.columns
    assert "y_true" not in lgbm_ranked.columns


def test_rankings_do_not_require_labels() -> None:
    label_free = _test_table().drop(columns=["y_true"])
    assert rank_graphsage(label_free)["batch_id"].tolist()[0] == "B003"
    assert rank_lightgbm(label_free)["batch_id"].tolist()[0] == "B003"
    assert rank_fifo(label_free, _fixture_inputs()["events"])["batch_id"].tolist()[0] == "B004"


def test_fifo_uses_earliest_timestamp_and_deterministic_tie_break() -> None:
    fifo = rank_fifo(_test_table(), _fixture_inputs()["events"])
    assert fifo["batch_id"].tolist() == ["B004", "B005", "B006", "B003"]
    assert "y_true" not in fifo.columns


def test_evaluate_ranked_strategy_known_example() -> None:
    table = _test_table()
    ranked = rank_graphsage(table).merge(table[["batch_id", "y_true"]], on="batch_id", validate="one_to_one")
    schedule = pd.DataFrame([{"budget_percentage": 50, "budget_count": 2}])
    result = evaluate_ranked_strategy(ranked, schedule, "GraphSAGE").iloc[0]
    assert result["intercepted_counterfeit_count"] == 1
    assert result["missed_counterfeit_count"] == 1
    assert result["interception_rate"] == pytest.approx(0.5)
    assert result["precision_at_k"] == pytest.approx(0.5)
    assert result["false_inspection_count"] == 1
    assert result["lift_vs_random"] == pytest.approx(1.0)


def test_expected_random_curve_uses_analytical_expectation() -> None:
    schedule = pd.DataFrame([{"budget_percentage": 50, "budget_count": 2}])
    result = build_expected_random_curve(4, 2, schedule).iloc[0]
    assert result["intercepted_counterfeit_count"] == pytest.approx(1.0)
    assert result["interception_rate"] == pytest.approx(0.5)
    assert result["precision_at_k"] == pytest.approx(0.5)
    assert result["lift_vs_random"] == pytest.approx(1.0)


def test_interception_curves_are_monotonic() -> None:
    table = _test_table()
    ranked = rank_fifo(table, _fixture_inputs()["events"]).merge(
        table[["batch_id", "y_true"]],
        on="batch_id",
        validate="one_to_one",
    )
    curve = evaluate_ranked_strategy(
        ranked,
        pd.DataFrame(
            [
                {"budget_percentage": 25, "budget_count": 1},
                {"budget_percentage": 50, "budget_count": 2},
                {"budget_percentage": 75, "budget_count": 3},
                {"budget_percentage": 100, "budget_count": 4},
            ]
        ),
        "FIFO",
    )
    assert curve["intercepted_counterfeit_count"].is_monotonic_increasing
    assert curve["interception_rate"].is_monotonic_increasing


def test_curve_summary_auc_and_budget_targets() -> None:
    curve = pd.DataFrame(
        {
            "strategy": ["GraphSAGE", "GraphSAGE", "GraphSAGE", "FIFO", "FIFO", "FIFO"],
            "budget_percentage": [1, 5, 10, 1, 5, 10],
            "budget_count": [1, 2, 3, 1, 2, 3],
            "interception_rate": [0.25, 0.50, 1.00, 0.00, 0.25, 0.40],
        }
    )
    summary = calculate_curve_summary(curve)
    gnn = summary.loc[summary["strategy"] == "GraphSAGE"].iloc[0]
    fifo = summary.loc[summary["strategy"] == "FIFO"].iloc[0]
    assert gnn["partial_interception_auc"] == pytest.approx(0.0525)
    assert gnn["normalized_interception_auc"] == pytest.approx(0.0525 / 0.09)
    assert np.isfinite(gnn["normalized_interception_auc"])
    assert 0.0 <= gnn["normalized_interception_auc"] <= 1.0
    assert gnn["budget_to_50_percent_interception"] == 5
    assert gnn["budget_to_80_percent_interception"] == 10
    assert gnn["budget_to_100_percent_interception"] == 10
    assert pd.isna(fifo["budget_to_50_percent_interception"])


def test_perfect_curve_has_normalized_auc_one_and_raw_auc_preserved() -> None:
    curve = pd.DataFrame(
        {
            "strategy": ["GraphSAGE", "GraphSAGE"],
            "budget_percentage": [1, 30],
            "budget_count": [4, 120],
            "interception_rate": [1.0, 1.0],
        }
    )
    summary = calculate_curve_summary(curve).iloc[0]
    assert summary["partial_interception_auc"] == pytest.approx(0.29)
    assert summary["normalized_interception_auc"] == pytest.approx(1.0)


def test_strategy_selection_uses_normalized_auc() -> None:
    summary = pd.DataFrame(
        {
            "strategy": ["GraphSAGE", "LightGBM"],
            "partial_interception_auc": [0.10, 0.20],
            "normalized_interception_auc": [0.90, 0.80],
            "interception_at_5_percent": [0.10, 0.10],
            "interception_at_10_percent": [0.10, 0.10],
        }
    )
    assert determine_best_strategy(summary) == "GraphSAGE"


def test_operational_plan_is_complete_ranked_and_ground_truth_free() -> None:
    risk_scores = _fixture_inputs()["batch_risk_scores"].assign(
        y_true=[0, 0, 0, 1, 0, 1],
        batch_authenticity=["genuine"] * 6,
        true_source_node_id=["N1"] * 6,
        inspection_priority=["low"] * 6,
    )
    plan = build_operational_inspection_plan(risk_scores, default_budget=3)
    assert len(plan) == 6
    assert plan["inspection_rank"].tolist() == [1, 2, 3, 4, 5, 6]
    assert plan["inspection_rank"].is_unique
    assert int(plan["selected_under_default_budget"].sum()) == 3
    forbidden = {
        "y_true",
        "batch_authenticity",
        "true_source_node_id",
        "inspection_priority",
    }
    assert not forbidden.intersection(plan.columns)


def test_run_inspection_optimization_writes_reports_and_figure(tmp_path: Path) -> None:
    _write_fixture_files(tmp_path)
    result = run_inspection_optimization(_config(tmp_path))
    outputs = result["outputs"]
    assert Path(outputs["json"]).exists()
    assert Path(outputs["markdown"]).exists()
    assert Path(outputs["curve_csv"]).exists()
    assert Path(outputs["summary_csv"]).exists()
    assert Path(outputs["operational_plan"]).exists()
    assert Path(outputs["figure"]).exists()
    payload = json.loads(Path(outputs["json"]).read_text(encoding="utf-8"))
    markdown = Path(outputs["markdown"]).read_text(encoding="utf-8")
    lightgbm = payload["strategies"]["LightGBM"]
    assert lightgbm["budget_to_50_percent_interception"] is None
    assert lightgbm["budget_to_80_percent_interception"] is None
    assert lightgbm["budget_to_100_percent_interception"] is None
    assert "Not reached" in markdown
    assert "nan" not in markdown.lower()
    serialized = Path(outputs["json"]).read_text(encoding="utf-8")
    assert "NaN" not in serialized
    assert "Infinity" not in serialized
    assert result["payload"]["quality_checks"]["attack_manifest_read"] is False
    assert result["payload"]["quality_checks"]["models_retrained"] is False
    assert result["payload"]["quality_checks"]["thresholds_changed"] is False
    assert result["payload"]["quality_checks"]["labels_used_only_for_evaluation"] is True


def test_run_inspection_optimization_is_deterministic(tmp_path: Path) -> None:
    _write_fixture_files(tmp_path)
    config = _config(tmp_path)
    first = run_inspection_optimization(config)
    second = run_inspection_optimization(config)
    pd.testing.assert_frame_equal(first["curve"], second["curve"])
    pd.testing.assert_frame_equal(first["summary"], second["summary"])
    pd.testing.assert_frame_equal(first["operational_plan"], second["operational_plan"])
