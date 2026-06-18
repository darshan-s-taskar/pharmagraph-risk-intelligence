"""Formal saved-model comparison and per-attack evaluation."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.models.baselines import compute_binary_metrics


MODEL_SPECS = {
    "Majority": {
        "key": "majority",
        "probability": "majority_probability",
        "prediction": "majority_prediction",
        "is_gnn": False,
    },
    "Rules Only": {
        "key": "rules_only",
        "probability": "rules_probability",
        "prediction": "rules_prediction",
        "is_gnn": False,
    },
    "Random Forest": {
        "key": "random_forest",
        "probability": "random_forest_probability",
        "prediction": "random_forest_prediction",
        "is_gnn": False,
    },
    "LightGBM": {
        "key": "lightgbm",
        "probability": "lightgbm_probability",
        "prediction": "lightgbm_prediction",
        "is_gnn": False,
    },
    "GraphSAGE": {
        "key": "graphsage",
        "probability": "gnn_probability",
        "prediction": "gnn_prediction",
        "is_gnn": True,
    },
}

BASELINE_MODEL_NAMES = ["Majority", "Rules Only", "Random Forest", "LightGBM"]
FIGURE_MODEL_NAMES = ["Rules Only", "Random Forest", "LightGBM", "GraphSAGE"]
PRIMARY_ATTACK_TYPES = [
    "counterfeit_source",
    "duplicate_scan",
    "custody_break",
    "route_deviation",
    "collusion",
]
METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "balanced_accuracy",
    "tn",
    "fp",
    "fn",
    "tp",
    "predicted_positive_count",
]
FORBIDDEN_EXPORT_COLUMNS = {
    "true_source_node_id",
    "inspection_priority",
}
LIMITATIONS = [
    "synthetic dataset",
    "one random seed in prototype phase",
    "only 20 counterfeit test batches",
    "overlapping attack categories",
    "per-attack groups may have small support",
    "five-seed evaluation remains for the paper phase",
]


def load_comparison_inputs(config: dict[str, Any]) -> dict[str, Any]:
    """Load saved prediction, result, split, and label files for Day 10."""
    results_dir = Path(config["paths"]["results_dir"])
    data_dir = Path(config["paths"]["data_dir"])
    paths = {
        "baselines_json": results_dir / "baselines.json",
        "baseline_predictions": results_dir / "baseline_predictions.csv",
        "gnn_json": results_dir / "gnn_sage.json",
        "gnn_predictions": results_dir / "gnn_sage_predictions.csv",
        "labels": data_dir / "labels_batches.csv",
        "splits": data_dir / "batch_splits.csv",
    }
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required comparison input not found ({name}): {path}")

    metadata_path = data_dir / "graph_metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else {}
    )
    return {
        "baselines_json": json.loads(paths["baselines_json"].read_text(encoding="utf-8")),
        "baseline_predictions": pd.read_csv(paths["baseline_predictions"]),
        "gnn_json": json.loads(paths["gnn_json"].read_text(encoding="utf-8")),
        "gnn_predictions": pd.read_csv(paths["gnn_predictions"]),
        "labels": pd.read_csv(
            paths["labels"],
            usecols=["batch_id", "batch_authenticity", "attack_types"],
        ),
        "splits": pd.read_csv(paths["splits"]),
        "metadata": metadata,
    }


def validate_prediction_alignment(
    baseline_predictions: pd.DataFrame,
    gnn_predictions: pd.DataFrame,
    splits: pd.DataFrame,
    labels: pd.DataFrame,
) -> None:
    """Validate saved prediction files align exactly by batch and split."""
    for name, dataframe in [
        ("baseline_predictions", baseline_predictions),
        ("gnn_predictions", gnn_predictions),
        ("batch_splits", splits),
        ("labels_batches", labels),
    ]:
        if "batch_id" not in dataframe.columns:
            raise ValueError(f"{name} must contain batch_id.")
        if dataframe["batch_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate batch_id values.")

    baseline_ids = set(baseline_predictions["batch_id"])
    gnn_ids = set(gnn_predictions["batch_id"])
    split_ids = set(splits["batch_id"])
    label_ids = set(labels["batch_id"])
    if baseline_ids != gnn_ids:
        raise ValueError("Baseline and GraphSAGE batch IDs must match.")
    if baseline_ids != split_ids:
        raise ValueError("batch_splits.csv must match prediction batch IDs.")
    if baseline_ids != label_ids:
        raise ValueError("labels_batches.csv must match prediction batch IDs.")

    baseline_indexed = baseline_predictions.set_index("batch_id")
    gnn_indexed = gnn_predictions.set_index("batch_id")
    split_indexed = splits.set_index("batch_id")
    labels_indexed = labels.set_index("batch_id")

    if not baseline_indexed["split"].equals(gnn_indexed.loc[baseline_indexed.index, "split"]):
        raise ValueError("Split values differ between prediction files.")
    if not baseline_indexed["y_true"].equals(gnn_indexed.loc[baseline_indexed.index, "y_true"]):
        raise ValueError("y_true values differ between prediction files.")
    if not baseline_indexed["split"].equals(split_indexed.loc[baseline_indexed.index, "split"]):
        raise ValueError("batch_splits.csv disagrees with prediction splits.")

    if not set(baseline_predictions["split"]).issubset({"train", "val", "test"}):
        raise ValueError("Prediction split values must be train, val, or test.")
    if not set(baseline_predictions["y_true"]).issubset({0, 1}):
        raise ValueError("y_true must contain only 0 and 1.")
    for model_name, spec in MODEL_SPECS.items():
        prediction_column = spec["prediction"]
        frame = gnn_predictions if spec["is_gnn"] else baseline_predictions
        if prediction_column not in frame.columns:
            raise ValueError(f"Missing prediction column for {model_name}: {prediction_column}")
        if not set(frame[prediction_column]).issubset({0, 1}):
            raise ValueError(f"{prediction_column} must contain only 0 and 1.")

    probability_checks = [
        (baseline_predictions, "majority_probability"),
        (baseline_predictions, "random_forest_probability"),
        (baseline_predictions, "lightgbm_probability"),
        (gnn_predictions, "gnn_probability"),
    ]
    for frame, column in probability_checks:
        _validate_probability_column(frame, column)
    rules_score = pd.to_numeric(baseline_predictions["rules_score"], errors="coerce")
    if rules_score.isna().any() or not np.isfinite(rules_score.to_numpy()).all():
        raise ValueError("rules_score must be finite.")

    test_baseline = set(baseline_predictions.loc[baseline_predictions["split"] == "test", "batch_id"])
    test_gnn = set(gnn_predictions.loc[gnn_predictions["split"] == "test", "batch_id"])
    if test_baseline != test_gnn:
        raise ValueError("Test IDs must match across all model predictions.")

    authenticity_map = {"genuine": 0, "counterfeit": 1}
    mapped = labels_indexed.loc[baseline_indexed.index, "batch_authenticity"].map(authenticity_map)
    if mapped.isna().any():
        raise ValueError("batch_authenticity must be genuine or counterfeit.")
    if not mapped.astype(int).equals(baseline_indexed["y_true"].astype(int)):
        raise ValueError("batch_authenticity disagrees with y_true.")

    forbidden = FORBIDDEN_EXPORT_COLUMNS
    for name, dataframe in [
        ("baseline_predictions", baseline_predictions),
        ("gnn_predictions", gnn_predictions),
        ("labels", labels),
    ]:
        leaked = forbidden.intersection(dataframe.columns)
        if leaked:
            raise ValueError(f"{name} includes forbidden fields: {sorted(leaked)}")


def build_overall_comparison(
    merged_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Recompute overall test metrics from saved predictions only."""
    test = merged_predictions.loc[merged_predictions["split"] == "test"].copy()
    if test.empty:
        raise ValueError("Formal comparison requires test rows.")
    rows: list[dict[str, Any]] = []
    for model_name in MODEL_SPECS:
        metrics = _metrics_for_model(test, model_name)
        rows.append(
            {
                "model": model_name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "tn": metrics["true_negatives"],
                "fp": metrics["false_positives"],
                "fn": metrics["false_negatives"],
                "tp": metrics["true_positives"],
                "predicted_positive_count": metrics["predicted_positive_count"],
            }
        )
    overall = pd.DataFrame(rows)
    best_baseline = determine_best_non_gnn_baseline(overall)
    baseline_row = overall.loc[overall["model"] == best_baseline].iloc[0]
    overall["f1_delta_vs_best_baseline"] = overall["f1"] - float(baseline_row["f1"])
    overall["recall_delta_vs_best_baseline"] = (
        overall["recall"] - float(baseline_row["recall"])
    )
    overall["pr_auc_delta_vs_best_baseline"] = (
        overall["pr_auc"] - float(baseline_row["pr_auc"])
    )
    return overall.sort_values(
        ["f1", "pr_auc", "recall"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def determine_best_non_gnn_baseline(overall_df: pd.DataFrame) -> str:
    """Select strongest non-GNN baseline by F1, PR-AUC, then recall."""
    baseline_rows = overall_df.loc[overall_df["model"].isin(BASELINE_MODEL_NAMES)]
    if baseline_rows.empty:
        raise ValueError("No non-GNN baselines found.")
    best = baseline_rows.sort_values(
        ["f1", "pr_auc", "recall", "model"],
        ascending=[False, False, False, True],
    ).iloc[0]
    return str(best["model"])


def parse_attack_types(value: object) -> set[str]:
    """Parse semicolon/comma-separated attack categories."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return set()
    text = str(value).strip()
    if not text:
        return set()
    return {
        token.strip().lower()
        for token in re.split(r"[;,]", text)
        if token.strip()
    }


def build_per_attack_comparison(
    merged_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build long and wide subgroup recall tables for counterfeit test batches."""
    test_counterfeit = merged_predictions.loc[
        (merged_predictions["split"] == "test") & (merged_predictions["y_true"] == 1)
    ].copy()
    test_counterfeit["attack_type_set"] = test_counterfeit["attack_types"].map(
        parse_attack_types
    )
    cohort_masks: dict[str, pd.Series] = {}
    for attack_type in PRIMARY_ATTACK_TYPES:
        mask = test_counterfeit["attack_type_set"].map(lambda values, a=attack_type: a in values)
        if int(mask.sum()) > 0:
            cohort_masks[attack_type] = mask
    collusion_mask = test_counterfeit["attack_type_set"].map(lambda values: "collusion" in values)
    if int(collusion_mask.sum()) > 0:
        cohort_masks["collusion_any"] = collusion_mask
    non_collusion_mask = ~collusion_mask
    if int(non_collusion_mask.sum()) > 0:
        cohort_masks["non_collusion_counterfeit"] = non_collusion_mask
    relational_mask = test_counterfeit["attack_type_set"].map(
        lambda values: "collusion" in values
        and "custody_break" not in values
        and "duplicate_scan" not in values
    )
    if int(relational_mask.sum()) > 0:
        cohort_masks["collusion_without_obvious_local_attack"] = relational_mask

    long_rows: list[dict[str, Any]] = []
    for attack_type, mask in cohort_masks.items():
        cohort = test_counterfeit.loc[mask].copy()
        support = int(len(cohort))
        for model_name in MODEL_SPECS:
            prediction = cohort[_prediction_column(model_name)].astype(int)
            probability = _probability_series(cohort, model_name)
            detected_count = int(prediction.sum())
            missed_count = int(support - detected_count)
            long_rows.append(
                {
                    "attack_type": attack_type,
                    "support": support,
                    "model": model_name,
                    "detected_count": detected_count,
                    "missed_count": missed_count,
                    "detection_rate": float(detected_count / support),
                    "mean_probability": float(probability.mean()),
                    "median_probability": float(probability.median()),
                    "min_probability": float(probability.min()),
                    "max_probability": float(probability.max()),
                    "support_warning": support_interpretation(support),
                }
            )
    long_df = pd.DataFrame(long_rows)
    if long_df.empty:
        wide_df = pd.DataFrame(
            columns=[
                "attack_type",
                "support",
                "support_warning",
                "rules_only_detection_rate",
                "random_forest_detection_rate",
                "lightgbm_detection_rate",
                "graphsage_detection_rate",
                "graphsage_delta_vs_lightgbm",
                "graphsage_delta_vs_random_forest",
                "graphsage_delta_vs_best_baseline",
            ]
        )
        return long_df, wide_df

    rate_pivot = long_df.pivot(
        index=["attack_type", "support", "support_warning"],
        columns="model",
        values="detection_rate",
    ).reset_index()
    rate_pivot.columns.name = None
    wide_df = rate_pivot.rename(
        columns={
            "Rules Only": "rules_only_detection_rate",
            "Random Forest": "random_forest_detection_rate",
            "LightGBM": "lightgbm_detection_rate",
            "GraphSAGE": "graphsage_detection_rate",
            "Majority": "majority_detection_rate",
        }
    )
    for column in [
        "majority_detection_rate",
        "rules_only_detection_rate",
        "random_forest_detection_rate",
        "lightgbm_detection_rate",
        "graphsage_detection_rate",
    ]:
        if column not in wide_df.columns:
            wide_df[column] = np.nan
    wide_df["graphsage_delta_vs_lightgbm"] = (
        wide_df["graphsage_detection_rate"] - wide_df["lightgbm_detection_rate"]
    )
    wide_df["graphsage_delta_vs_random_forest"] = (
        wide_df["graphsage_detection_rate"] - wide_df["random_forest_detection_rate"]
    )
    best_baseline_rate = wide_df[
        [
            "rules_only_detection_rate",
            "random_forest_detection_rate",
            "lightgbm_detection_rate",
        ]
    ].max(axis=1)
    wide_df["graphsage_delta_vs_best_baseline"] = (
        wide_df["graphsage_detection_rate"] - best_baseline_rate
    )
    return long_df.sort_values(["attack_type", "model"]).reset_index(drop=True), wide_df.sort_values(
        "attack_type"
    ).reset_index(drop=True)


def support_interpretation(support: int) -> str:
    """Return a cautious interpretation label for subgroup support."""
    if support >= 5:
        return "descriptive result"
    if support >= 2:
        return "low-support warning"
    if support == 1:
        return "anecdotal only"
    return "not evaluated"


def build_model_agreement(
    merged_predictions: pd.DataFrame,
    best_baseline_name: str,
) -> pd.DataFrame:
    """Count pairwise correctness agreement on test cohorts."""
    test = merged_predictions.loc[merged_predictions["split"] == "test"].copy()
    test["attack_type_set"] = test["attack_types"].map(parse_attack_types)
    cohorts = {
        "all_test_batches": pd.Series(True, index=test.index),
        "genuine_test_batches": test["y_true"] == 0,
        "counterfeit_test_batches": test["y_true"] == 1,
    }
    collusion_mask = test["attack_type_set"].map(lambda values: "collusion" in values)
    if int(collusion_mask.sum()) > 0:
        cohorts["collusion_test_batches"] = collusion_mask

    rows: list[dict[str, Any]] = []
    baseline_correct_all = (
        test[_prediction_column(best_baseline_name)].astype(int) == test["y_true"].astype(int)
    )
    graphsage_correct_all = test["gnn_prediction"].astype(int) == test["y_true"].astype(int)
    for cohort, mask in cohorts.items():
        baseline_correct = baseline_correct_all.loc[mask]
        graphsage_correct = graphsage_correct_all.loc[mask]
        total = int(mask.sum())
        rows.append(
            {
                "cohort": cohort,
                "total": total,
                "both_correct": int((graphsage_correct & baseline_correct).sum()),
                "graphsage_only_correct": int((graphsage_correct & ~baseline_correct).sum()),
                "baseline_only_correct": int((~graphsage_correct & baseline_correct).sum()),
                "both_wrong": int((~graphsage_correct & ~baseline_correct).sum()),
            }
        )
    return pd.DataFrame(rows)


def build_error_analysis(
    merged_predictions: pd.DataFrame,
    best_baseline_name: str,
) -> pd.DataFrame:
    """Create one test-batch row explaining GraphSAGE vs best baseline errors."""
    test = merged_predictions.loc[merged_predictions["split"] == "test"].copy()
    best_baseline_correct = (
        test[_prediction_column(best_baseline_name)].astype(int) == test["y_true"].astype(int)
    )
    gnn_correct = test["gnn_prediction"].astype(int) == test["y_true"].astype(int)
    output = pd.DataFrame(
        {
            "batch_id": test["batch_id"].astype(str),
            "y_true": test["y_true"].astype(int),
            "attack_types": test["attack_types"].fillna("").astype(str),
            "rules_prediction": test["rules_prediction"].astype(int),
            "random_forest_prediction": test["random_forest_prediction"].astype(int),
            "lightgbm_prediction": test["lightgbm_prediction"].astype(int),
            "gnn_prediction": test["gnn_prediction"].astype(int),
            "random_forest_probability": test["random_forest_probability"].astype(float),
            "lightgbm_probability": test["lightgbm_probability"].astype(float),
            "gnn_probability": test["gnn_probability"].astype(float),
            "best_baseline_correct": best_baseline_correct.astype(bool),
            "gnn_correct": gnn_correct.astype(bool),
        }
    )
    output["outcome_category"] = [
        _outcome_category(bool(gnn_ok), bool(baseline_ok))
        for gnn_ok, baseline_ok in zip(
            output["gnn_correct"],
            output["best_baseline_correct"],
        )
    ]
    forbidden = FORBIDDEN_EXPORT_COLUMNS.intersection(output.columns)
    if forbidden:
        raise ValueError(f"Error-analysis output includes forbidden fields: {sorted(forbidden)}")
    return output


def generate_conclusion(
    overall_df: pd.DataFrame,
    per_attack_wide_df: pd.DataFrame,
) -> str:
    """Generate a cautious paper-ready conclusion from observed results."""
    best_overall = str(overall_df.sort_values("f1", ascending=False).iloc[0]["model"])
    best_baseline = determine_best_non_gnn_baseline(overall_df)
    if best_overall != "GraphSAGE":
        return (
            "The current test split does not demonstrate an overall GraphSAGE "
            "advantage. Results should be reported without modifying the model "
            "based on test performance."
        )

    collusion_row = _collusion_summary_row(per_attack_wide_df)
    if collusion_row is None or int(collusion_row["support"]) < 5:
        return (
            "GraphSAGE achieved the highest overall F1, but the collusion subgroup "
            "is too small for a strong attack-specific conclusion."
        )
    best_baseline_column = _baseline_detection_column(best_baseline)
    if float(collusion_row["graphsage_detection_rate"]) > float(
        collusion_row[best_baseline_column]
    ):
        return (
            "GraphSAGE achieved the highest overall test F1 and detected a larger "
            "proportion of collusion cases than the strongest tabular baseline. "
            "This result is consistent with the hypothesis that message passing "
            "helps capture relational supply-chain patterns."
        )
    return (
        "GraphSAGE achieved stronger overall performance, but no collusion-specific "
        "advantage was observed in this test split. This remains a limitation "
        "requiring multi-seed evaluation."
    )


def write_comparison_markdown(
    output_path: Path,
    overall_df: pd.DataFrame,
    per_attack_wide_df: pd.DataFrame,
    agreement_df: pd.DataFrame,
    conclusion: str,
    best_baseline_name: str,
) -> Path:
    """Write a readable Markdown comparison report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overall_display = overall_df[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "balanced_accuracy",
            "fp",
            "fn",
        ]
    ].copy()
    best_f1 = float(overall_display["f1"].max())
    overall_display["model"] = [
        f"**{model}**" if abs(float(f1) - best_f1) < 1e-12 else str(model)
        for model, f1 in zip(overall_display["model"], overall_display["f1"])
    ]
    per_attack_display = per_attack_wide_df[
        [
            "attack_type",
            "support",
            "rules_only_detection_rate",
            "random_forest_detection_rate",
            "lightgbm_detection_rate",
            "graphsage_detection_rate",
            "graphsage_delta_vs_lightgbm",
            "graphsage_delta_vs_best_baseline",
            "support_warning",
        ]
    ].rename(
        columns={
            "attack_type": "Attack Type",
            "support": "Support",
            "rules_only_detection_rate": "Rules Only",
            "random_forest_detection_rate": "Random Forest",
            "lightgbm_detection_rate": "LightGBM",
            "graphsage_detection_rate": "GraphSAGE",
            "graphsage_delta_vs_lightgbm": "GNN - LightGBM",
            "graphsage_delta_vs_best_baseline": "GNN - Best Baseline",
            "support_warning": "Support Warning",
        }
    )
    lines = [
        "# PharmaGraph-Integrity Model Comparison",
        "",
        "## Evaluation Protocol",
        "",
        "- Fixed 60/20/20 counterfeit split across train/validation/test.",
        "- Test set used only for final evaluation.",
        "- Evaluation uses 400 test batches with 20 counterfeit test batches.",
        "- Models and thresholds were fixed before Day 10.",
        "- No retraining occurred.",
        "- Attack ground truth was used only for post-hoc analysis.",
        "",
        "## Overall Test Results",
        "",
        _markdown_table(overall_display),
        "",
        "## GraphSAGE Improvement",
        "",
    ]
    graph_row = overall_df.loc[overall_df["model"] == "GraphSAGE"].iloc[0]
    lines.extend(
        [
            f"- Strongest non-GNN baseline: {best_baseline_name}.",
            f"- F1 absolute difference: {graph_row['f1_delta_vs_best_baseline']:.4f}.",
            f"- Recall absolute difference: {graph_row['recall_delta_vs_best_baseline']:.4f}.",
            f"- PR-AUC absolute difference: {graph_row['pr_auc_delta_vs_best_baseline']:.4f}.",
            "",
            "## Per-Attack Detection",
            "",
            "Attack-type cohorts overlap; a batch may contribute to multiple rows, so support counts should not be summed.",
            "",
            _markdown_table(per_attack_display),
            "",
            "## Model Agreement",
            "",
            _markdown_table(agreement_df),
            "",
            "## Key Findings",
            "",
            f"- Best overall model: {overall_df.iloc[0]['model']}.",
            f"- Strongest non-GNN baseline: {best_baseline_name}.",
            f"- GraphSAGE test F1: {float(graph_row['f1']):.4f}.",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend([f"- {limitation}." for limitation in LIMITATIONS])
    lines.extend(["", "## Conclusion", "", conclusion, ""])
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_comparison(config: dict[str, Any]) -> dict[str, Any]:
    """Run Day 10 saved-prediction model comparison and save artifacts."""
    inputs = load_comparison_inputs(config)
    validate_prediction_alignment(
        inputs["baseline_predictions"],
        inputs["gnn_predictions"],
        inputs["splits"],
        inputs["labels"],
    )
    merged = _merge_predictions(
        inputs["baseline_predictions"],
        inputs["gnn_predictions"],
        inputs["labels"],
    )
    overall_df = build_overall_comparison(merged)
    verify_saved_metrics(
        overall_df,
        inputs["baselines_json"],
        inputs["gnn_json"],
    )
    best_baseline = determine_best_non_gnn_baseline(overall_df)
    best_overall_model = str(overall_df.iloc[0]["model"])
    per_attack_long_df, per_attack_wide_df = build_per_attack_comparison(merged)
    agreement_df = build_model_agreement(merged, best_baseline)
    error_df = build_error_analysis(merged, best_baseline)
    conclusion = generate_conclusion(overall_df, per_attack_wide_df)

    results_dir = Path(config["paths"]["results_dir"])
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    comparison_table_path = results_dir / "comparison_table.csv"
    per_attack_path = results_dir / "per_attack_comparison.csv"
    agreement_path = results_dir / "model_agreement.csv"
    error_path = results_dir / "test_batch_error_analysis.csv"
    json_path = results_dir / "comparison.json"
    markdown_path = results_dir / "comparison.md"
    model_figure_path = figures_dir / "model_comparison.png"
    attack_figure_path = figures_dir / "per_attack_detection.png"

    overall_df.to_csv(comparison_table_path, index=False)
    per_attack_long_df.to_csv(per_attack_path, index=False)
    agreement_df.to_csv(agreement_path, index=False)
    error_df.to_csv(error_path, index=False)
    write_comparison_markdown(
        markdown_path,
        overall_df,
        per_attack_wide_df,
        agreement_df,
        conclusion,
        best_baseline,
    )
    create_model_comparison_figure(overall_df, model_figure_path)
    create_per_attack_detection_figure(per_attack_wide_df, attack_figure_path)

    graph_row = overall_df.loc[overall_df["model"] == "GraphSAGE"].iloc[0]
    baseline_row = overall_df.loc[overall_df["model"] == best_baseline].iloc[0]
    payload = {
        "project": config["project"]["name"],
        "task": "batch_authenticity",
        "evaluation_split": "test",
        "test_batch_count": int((merged["split"] == "test").sum()),
        "test_positive_count": int(
            ((merged["split"] == "test") & (merged["y_true"] == 1)).sum()
        ),
        "overall_models": {
            str(row["model"]): _row_metrics(row)
            for _, row in overall_df.iterrows()
        },
        "best_overall_model": best_overall_model,
        "best_non_gnn_baseline": best_baseline,
        "graphsage_improvement": {
            "f1_absolute": float(graph_row["f1"] - baseline_row["f1"]),
            "f1_relative_percent": float(
                ((graph_row["f1"] - baseline_row["f1"]) / baseline_row["f1"]) * 100.0
            )
            if float(baseline_row["f1"]) != 0.0
            else 0.0,
            "recall_absolute": float(graph_row["recall"] - baseline_row["recall"]),
            "pr_auc_absolute": float(graph_row["pr_auc"] - baseline_row["pr_auc"]),
        },
        "per_attack_summary": per_attack_wide_df.to_dict("records"),
        "agreement_summary": {
            str(row["cohort"]): {
                "total": int(row["total"]),
                "both_correct": int(row["both_correct"]),
                "graphsage_only_correct": int(row["graphsage_only_correct"]),
                "baseline_only_correct": int(row["baseline_only_correct"]),
                "both_wrong": int(row["both_wrong"]),
            }
            for _, row in agreement_df.iterrows()
        },
        "quality_checks": {
            "prediction_ids_aligned": True,
            "test_only_evaluation": True,
            "saved_metrics_verified": True,
            "models_retrained": False,
            "thresholds_changed": False,
            "attack_manifest_read": False,
        },
        "conclusion": conclusion,
        "limitations": LIMITATIONS,
    }
    json_path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")
    return {
        "payload": payload,
        "overall_df": overall_df,
        "per_attack_long_df": per_attack_long_df,
        "per_attack_wide_df": per_attack_wide_df,
        "agreement_df": agreement_df,
        "error_df": error_df,
        "paths": {
            "comparison_json": str(json_path),
            "comparison_table": str(comparison_table_path),
            "per_attack": str(per_attack_path),
            "agreement": str(agreement_path),
            "error_analysis": str(error_path),
            "markdown": str(markdown_path),
            "model_figure": str(model_figure_path),
            "per_attack_figure": str(attack_figure_path),
        },
    }


def verify_saved_metrics(
    overall_df: pd.DataFrame,
    baselines_json: dict[str, Any],
    gnn_json: dict[str, Any],
    tolerance: float = 1e-8,
) -> None:
    """Verify saved JSON test metrics match recomputed saved predictions."""
    expected_by_model = {
        "Majority": baselines_json["models"]["majority"]["test_metrics"],
        "Rules Only": baselines_json["models"]["rules_only"]["test_metrics"],
        "Random Forest": baselines_json["models"]["random_forest"]["test_metrics"],
        "LightGBM": baselines_json["models"]["lightgbm"]["test_metrics"],
        "GraphSAGE": gnn_json["test_metrics"],
    }
    metric_mapping = {
        "tn": "true_negatives",
        "fp": "false_positives",
        "fn": "false_negatives",
        "tp": "true_positives",
    }
    for model_name, expected in expected_by_model.items():
        row = overall_df.loc[overall_df["model"] == model_name].iloc[0]
        for metric in METRIC_COLUMNS:
            expected_key = metric_mapping.get(metric, metric)
            actual_value = float(row[metric])
            expected_value = float(expected[expected_key])
            if abs(actual_value - expected_value) > tolerance:
                raise ValueError(
                    f"Saved metric mismatch for {model_name} {metric}: "
                    f"{actual_value} != {expected_value}"
                )


def create_model_comparison_figure(overall_df: pd.DataFrame, output_path: Path) -> Path:
    """Create grouped metric bars for overall model comparison."""
    figure_df = overall_df.loc[overall_df["model"].isin(FIGURE_MODEL_NAMES)].copy()
    figure_df["model"] = pd.Categorical(
        figure_df["model"],
        categories=FIGURE_MODEL_NAMES,
        ordered=True,
    )
    figure_df = figure_df.sort_values("model")
    metrics = ["precision", "recall", "f1", "pr_auc"]
    x = np.arange(len(figure_df))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10, 5))
    for offset, metric in enumerate(metrics):
        ax.bar(
            x + (offset - 1.5) * width,
            figure_df[metric].astype(float),
            width,
            label=metric,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(figure_df["model"], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison on Fixed Test Split")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def create_per_attack_detection_figure(
    per_attack_wide_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Create grouped bars for per-attack detection rates."""
    plot_df = per_attack_wide_df.loc[per_attack_wide_df["support"] > 0].copy()
    models = [
        ("Random Forest", "random_forest_detection_rate"),
        ("LightGBM", "lightgbm_detection_rate"),
        ("GraphSAGE", "graphsage_detection_rate"),
    ]
    x = np.arange(len(plot_df))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12, 5))
    for offset, (label, column) in enumerate(models):
        ax.bar(
            x + (offset - 1) * width,
            plot_df[column].astype(float),
            width,
            label=label,
        )
    labels = [
        f"{attack}\n(n={support})"
        for attack, support in zip(plot_df["attack_type"], plot_df["support"])
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Detection Rate")
    ax.set_title("Per-Attack Detection Rates (Overlapping Cohorts)")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def main() -> None:
    """CLI entry point for Day 10 evaluation comparison."""
    config = load_config()
    result = run_comparison(config)
    payload = result["payload"]
    overall_df = result["overall_df"]
    per_attack_wide_df = result["per_attack_wide_df"]
    agreement_df = result["agreement_df"]
    graph_row = overall_df.loc[overall_df["model"] == "GraphSAGE"].iloc[0]

    print("Model comparison complete.")
    print(f"Test batch count: {payload['test_batch_count']}")
    print(f"Counterfeit test count: {payload['test_positive_count']}")
    print("Overall comparison:")
    print(overall_df[["model", *METRIC_COLUMNS]].to_string(index=False))
    print(f"Strongest baseline: {payload['best_non_gnn_baseline']}")
    print(f"Best overall model: {payload['best_overall_model']}")
    print(
        "GraphSAGE absolute F1 improvement: "
        f"{payload['graphsage_improvement']['f1_absolute']:.4f}"
    )
    print("Per-attack comparison:")
    print(per_attack_wide_df.to_string(index=False))
    collusion_row = _collusion_summary_row(per_attack_wide_df)
    if collusion_row is not None:
        print(f"Collusion support: {int(collusion_row['support'])}")
        print(
            "Collusion detection rates: "
            f"RF={collusion_row['random_forest_detection_rate']:.4f}, "
            f"LightGBM={collusion_row['lightgbm_detection_rate']:.4f}, "
            f"GraphSAGE={collusion_row['graphsage_detection_rate']:.4f}"
        )
    print("Agreement counts:")
    print(agreement_df.to_string(index=False))
    print(f"Conclusion: {payload['conclusion']}")
    print(f"Output paths: {result['paths']}")
    print("Models retrained: False")
    print("Thresholds changed: False")
    print("Test-only evaluation: True")
    print("attack_manifest.csv read: False")
    print(f"GraphSAGE test F1: {float(graph_row['f1']):.4f}")


def _merge_predictions(
    baseline_predictions: pd.DataFrame,
    gnn_predictions: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    baseline = baseline_predictions.copy()
    test_rules_max = max(
        float(baseline.loc[baseline["split"] == "test", "rules_score"].max()),
        1.0,
    )
    baseline["rules_probability"] = np.clip(
        baseline["rules_score"].astype(float) / test_rules_max,
        0.0,
        1.0,
    )
    gnn_subset = gnn_predictions[
        ["batch_id", "graph_index", "gnn_probability", "gnn_prediction"]
    ].copy()
    merged = baseline.merge(gnn_subset, on="batch_id", validate="one_to_one")
    merged = merged.merge(
        labels[["batch_id", "batch_authenticity", "attack_types"]],
        on="batch_id",
        validate="one_to_one",
    )
    return merged


def _metrics_for_model(test_df: pd.DataFrame, model_name: str) -> dict[str, Any]:
    probability = _probability_series(test_df, model_name)
    prediction = test_df[_prediction_column(model_name)].astype(int)
    return compute_binary_metrics(test_df["y_true"].astype(int), prediction, probability)


def _probability_series(dataframe: pd.DataFrame, model_name: str) -> pd.Series:
    column = MODEL_SPECS[model_name]["probability"]
    return pd.to_numeric(dataframe[column], errors="raise").astype(float)


def _prediction_column(model_name: str) -> str:
    return str(MODEL_SPECS[model_name]["prediction"])


def _validate_probability_column(dataframe: pd.DataFrame, column: str) -> None:
    if column not in dataframe.columns:
        raise ValueError(f"Missing probability column: {column}")
    values = pd.to_numeric(dataframe[column], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{column} contains non-finite probabilities.")
    if not values.between(0.0, 1.0).all():
        raise ValueError(f"{column} probabilities must be between 0 and 1.")


def _baseline_detection_column(best_baseline_name: str) -> str:
    mapping = {
        "Majority": "rules_only_detection_rate",
        "Rules Only": "rules_only_detection_rate",
        "Random Forest": "random_forest_detection_rate",
        "LightGBM": "lightgbm_detection_rate",
    }
    return mapping.get(best_baseline_name, "random_forest_detection_rate")


def _collusion_summary_row(per_attack_wide_df: pd.DataFrame) -> pd.Series | None:
    if per_attack_wide_df.empty:
        return None
    for attack_type in ["collusion_any", "collusion"]:
        rows = per_attack_wide_df.loc[per_attack_wide_df["attack_type"] == attack_type]
        if not rows.empty:
            return rows.iloc[0]
    return None


def _outcome_category(gnn_correct: bool, baseline_correct: bool) -> str:
    if gnn_correct and baseline_correct:
        return "both_correct"
    if gnn_correct and not baseline_correct:
        return "gnn_only_correct"
    if not gnn_correct and baseline_correct:
        return "baseline_only_correct"
    return "both_wrong"


def _row_metrics(row: pd.Series) -> dict[str, Any]:
    return {
        column: _jsonable(row[column])
        for column in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "balanced_accuracy",
            "tn",
            "fp",
            "fn",
            "tp",
            "predicted_positive_count",
            "f1_delta_vs_best_baseline",
            "recall_delta_vs_best_baseline",
            "pr_auc_delta_vs_best_baseline",
        ]
    }


def _markdown_table(dataframe: pd.DataFrame) -> str:
    if dataframe.empty:
        return "_No rows._"
    columns = list(dataframe.columns)
    rows = [
        "| " + " | ".join(str(column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in dataframe.iterrows():
        values = [_format_markdown_value(row[column]) for column in columns]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def _format_markdown_value(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, pd.Series):
        return value.to_dict()
    return value


if __name__ == "__main__":
    main()
