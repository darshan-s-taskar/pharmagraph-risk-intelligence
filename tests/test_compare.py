"""Tests for Day 10 saved-model comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.evaluation import compare
from src.evaluation.compare import (
    build_error_analysis,
    build_model_agreement,
    build_overall_comparison,
    build_per_attack_comparison,
    create_model_comparison_figure,
    create_per_attack_detection_figure,
    determine_best_non_gnn_baseline,
    generate_conclusion,
    parse_attack_types,
    run_comparison,
    validate_prediction_alignment,
    verify_saved_metrics,
    write_comparison_markdown,
)


def _fixture_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    batch_ids = [f"B{i:06d}" for i in range(1, 9)]
    splits = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "split": ["train", "val", "test", "test", "test", "test", "test", "test"],
        }
    )
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    baseline = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "split": splits["split"],
            "y_true": y_true,
            "majority_probability": [0.0] * 8,
            "majority_prediction": [0] * 8,
            "rules_score": [0, 0, 0, 0, 0, 1, 0, 0],
            "rules_prediction": [0, 0, 0, 0, 0, 1, 0, 0],
            "random_forest_probability": [0.9, 0.9, 0.1, 0.2, 0.8, 0.7, 0.4, 0.3],
            "random_forest_prediction": [1, 1, 0, 0, 1, 1, 0, 0],
            "lightgbm_probability": [0.9, 0.9, 0.1, 0.6, 0.9, 0.8, 0.7, 0.4],
            "lightgbm_prediction": [1, 1, 0, 1, 1, 1, 1, 0],
        }
    )
    gnn = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "graph_index": list(range(100, 108)),
            "split": splits["split"],
            "y_true": y_true,
            "gnn_probability": [0.9, 0.9, 0.1, 0.2, 0.9, 0.8, 0.7, 0.6],
            "gnn_prediction": [1, 1, 0, 0, 1, 1, 1, 1],
        }
    )
    labels = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "batch_authenticity": [
                "genuine",
                "genuine",
                "genuine",
                "genuine",
                "counterfeit",
                "counterfeit",
                "counterfeit",
                "counterfeit",
            ],
            "attack_types": [
                "",
                "",
                "",
                "",
                "collusion; custody_break",
                "collusion, duplicate_scan",
                "collusion",
                "route_deviation",
            ],
        }
    )
    return baseline, gnn, splits, labels


def _merged_fixture() -> pd.DataFrame:
    baseline, gnn, _, labels = _fixture_frames()
    return compare._merge_predictions(baseline, gnn, labels)


def _json_payloads(overall_df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    full_name_to_key = {
        "Majority": "majority",
        "Rules Only": "rules_only",
        "Random Forest": "random_forest",
        "LightGBM": "lightgbm",
    }
    metric_key_map = {
        "tn": "true_negatives",
        "fp": "false_positives",
        "fn": "false_negatives",
        "tp": "true_positives",
    }
    baselines = {"models": {}}
    for display_name, key in full_name_to_key.items():
        row = overall_df.loc[overall_df["model"] == display_name].iloc[0]
        baselines["models"][key] = {
            "test_metrics": {
                metric_key_map.get(column, column): float(row[column])
                for column in compare.METRIC_COLUMNS
            }
        }
    gnn_row = overall_df.loc[overall_df["model"] == "GraphSAGE"].iloc[0]
    gnn = {
        "test_metrics": {
            metric_key_map.get(column, column): float(gnn_row[column])
            for column in compare.METRIC_COLUMNS
        }
    }
    return baselines, gnn


def _write_comparison_inputs(tmp_path: Path) -> dict[str, Any]:
    baseline, gnn, splits, labels = _fixture_frames()
    merged = compare._merge_predictions(baseline, gnn, labels)
    overall = build_overall_comparison(merged)
    baselines_json, gnn_json = _json_payloads(overall)
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    baseline.to_csv(results_dir / "baseline_predictions.csv", index=False)
    gnn.to_csv(results_dir / "gnn_sage_predictions.csv", index=False)
    splits.to_csv(data_dir / "batch_splits.csv", index=False)
    labels.to_csv(data_dir / "labels_batches.csv", index=False)
    (results_dir / "baselines.json").write_text(json.dumps(baselines_json))
    (results_dir / "gnn_sage.json").write_text(json.dumps(gnn_json))
    return {
        "project": {"name": "PharmaGraph-Integrity", "seed": 7},
        "paths": {"data_dir": str(data_dir), "results_dir": str(results_dir)},
    }


def test_prediction_validation_rejects_duplicate_and_missing_ids() -> None:
    baseline, gnn, splits, labels = _fixture_frames()
    duplicate = baseline.copy()
    duplicate.loc[1, "batch_id"] = duplicate.loc[0, "batch_id"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_prediction_alignment(duplicate, gnn, splits, labels)

    missing = gnn.iloc[:-1].copy()
    with pytest.raises(ValueError, match="batch IDs"):
        validate_prediction_alignment(baseline, missing, splits, labels)


def test_prediction_validation_rejects_mismatches() -> None:
    baseline, gnn, splits, labels = _fixture_frames()
    bad_split = gnn.copy()
    bad_split.loc[2, "split"] = "val"
    with pytest.raises(ValueError, match="Split"):
        validate_prediction_alignment(baseline, bad_split, splits, labels)

    bad_y = gnn.copy()
    bad_y.loc[2, "y_true"] = 1
    with pytest.raises(ValueError, match="y_true"):
        validate_prediction_alignment(baseline, bad_y, splits, labels)

    bad_splits = splits.copy()
    bad_splits.loc[2, "split"] = "train"
    with pytest.raises(ValueError, match="batch_splits"):
        validate_prediction_alignment(baseline, gnn, bad_splits, labels)


def test_prediction_validation_rejects_invalid_values() -> None:
    baseline, gnn, splits, labels = _fixture_frames()
    bad_probability = baseline.copy()
    bad_probability.loc[2, "lightgbm_probability"] = 1.5
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate_prediction_alignment(bad_probability, gnn, splits, labels)

    bad_prediction = gnn.copy()
    bad_prediction.loc[2, "gnn_prediction"] = 2
    with pytest.raises(ValueError, match="0 and 1"):
        validate_prediction_alignment(baseline, bad_prediction, splits, labels)


def test_overall_metrics_use_only_test_rows_and_match_known_example() -> None:
    merged = _merged_fixture()
    overall = build_overall_comparison(merged)
    rf = overall.loc[overall["model"] == "Random Forest"].iloc[0]

    assert rf["tp"] == 2
    assert rf["tn"] == 2
    assert rf["fp"] == 0
    assert rf["fn"] == 2
    assert rf["precision"] == 1.0
    assert rf["recall"] == 0.5
    assert pytest.approx(rf["f1"]) == 2 / 3


def test_strongest_baseline_tie_breaks_by_pr_auc_then_recall() -> None:
    overall = pd.DataFrame(
        {
            "model": ["Rules Only", "Random Forest", "LightGBM", "GraphSAGE"],
            "f1": [0.5, 0.8, 0.8, 0.9],
            "pr_auc": [0.4, 0.7, 0.9, 0.95],
            "recall": [0.8, 0.9, 0.7, 1.0],
        }
    )
    assert determine_best_non_gnn_baseline(overall) == "LightGBM"

    overall.loc[overall["model"] == "LightGBM", "pr_auc"] = 0.7
    assert determine_best_non_gnn_baseline(overall) == "Random Forest"


def test_attack_type_parsing_variants() -> None:
    assert parse_attack_types("collusion; custody_break") == {
        "collusion",
        "custody_break",
    }
    assert parse_attack_types("collusion, duplicate_scan") == {
        "collusion",
        "duplicate_scan",
    }
    assert parse_attack_types("") == set()
    assert parse_attack_types(np.nan) == set()


def test_per_attack_overlap_support_detection_and_cohorts() -> None:
    long_df, wide_df = build_per_attack_comparison(_merged_fixture())
    collusion = wide_df.loc[wide_df["attack_type"] == "collusion"].iloc[0]
    custody = wide_df.loc[wide_df["attack_type"] == "custody_break"].iloc[0]
    relational = wide_df.loc[
        wide_df["attack_type"] == "collusion_without_obvious_local_attack"
    ].iloc[0]
    non_collusion = wide_df.loc[
        wide_df["attack_type"] == "non_collusion_counterfeit"
    ].iloc[0]

    assert int(collusion["support"]) == 3
    assert int(custody["support"]) == 1
    assert int(relational["support"]) == 1
    assert int(non_collusion["support"]) == 1
    assert pytest.approx(collusion["graphsage_detection_rate"]) == 1.0
    assert "precision" not in long_df.columns
    assert "counterfeit_source" not in set(wide_df["attack_type"])


def test_agreement_counts_sum_to_cohort_total_and_error_output() -> None:
    merged = _merged_fixture()
    agreement = build_model_agreement(merged, "LightGBM")
    for _, row in agreement.iterrows():
        assert (
            row["both_correct"]
            + row["graphsage_only_correct"]
            + row["baseline_only_correct"]
            + row["both_wrong"]
            == row["total"]
        )

    errors = build_error_analysis(merged, "LightGBM")
    assert len(errors) == int((merged["split"] == "test").sum())
    assert set(errors["outcome_category"]).issubset(
        {"both_correct", "gnn_only_correct", "baseline_only_correct", "both_wrong"}
    )
    assert {"true_source_node_id", "inspection_priority"}.isdisjoint(errors.columns)


def test_graphsage_improvements_and_conclusion() -> None:
    overall = build_overall_comparison(_merged_fixture())
    _, wide = build_per_attack_comparison(_merged_fixture())
    graph = overall.loc[overall["model"] == "GraphSAGE"].iloc[0]
    baseline = overall.loc[overall["model"] == "LightGBM"].iloc[0]

    assert pytest.approx(graph["f1_delta_vs_best_baseline"]) == graph["f1"] - baseline["f1"]
    conclusion = generate_conclusion(overall, wide)
    assert "GraphSAGE achieved the highest overall F1" in conclusion


def test_markdown_and_figures_are_created(tmp_path: Path) -> None:
    overall = build_overall_comparison(_merged_fixture())
    _, wide = build_per_attack_comparison(_merged_fixture())
    agreement = build_model_agreement(_merged_fixture(), "LightGBM")
    markdown = write_comparison_markdown(
        tmp_path / "comparison.md",
        overall,
        wide,
        agreement,
        "Cautious conclusion.",
        "LightGBM",
    )
    model_figure = create_model_comparison_figure(overall, tmp_path / "model.png")
    attack_figure = create_per_attack_detection_figure(wide, tmp_path / "attack.png")

    text = markdown.read_text()
    assert "Overall Test Results" in text
    assert "Per-Attack Detection" in text
    assert model_figure.exists()
    assert attack_figure.exists()


def test_verify_saved_metrics_detects_mismatch() -> None:
    overall = build_overall_comparison(_merged_fixture())
    baselines_json, gnn_json = _json_payloads(overall)
    verify_saved_metrics(overall, baselines_json, gnn_json)
    gnn_json["test_metrics"]["f1"] = 0.0
    with pytest.raises(ValueError, match="Saved metric mismatch"):
        verify_saved_metrics(overall, baselines_json, gnn_json)


def test_run_comparison_writes_outputs_and_is_deterministic(tmp_path: Path) -> None:
    config = _write_comparison_inputs(tmp_path)
    first = run_comparison(config)
    second = run_comparison(config)

    assert first["payload"]["quality_checks"]["attack_manifest_read"] is False
    assert first["payload"] == second["payload"]
    assert Path(first["paths"]["comparison_json"]).exists()
    assert Path(first["paths"]["markdown"]).exists()
    assert Path(first["paths"]["model_figure"]).exists()
    assert Path(first["paths"]["per_attack_figure"]).exists()


def test_attack_manifest_is_not_required(tmp_path: Path) -> None:
    config = _write_comparison_inputs(tmp_path)
    assert not (Path(config["paths"]["data_dir"]) / "attack_manifest.csv").exists()

    result = run_comparison(config)

    assert result["payload"]["quality_checks"]["attack_manifest_read"] is False
