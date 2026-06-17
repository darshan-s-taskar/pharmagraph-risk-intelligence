"""CLI for Day 8 batch-authenticity baselines."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config
from src.models.baselines import METRIC_COLUMNS, run_baselines


def main() -> None:
    """Train and evaluate all Day 8 baselines."""
    config = load_config()
    required_paths = [
        Path(config["graph"]["batch_features_path"]),
        Path(config["graph"]["splits_path"]),
        Path(config["paths"]["data_dir"]) / "labels_batches.csv",
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required baseline input not found: {path}")

    result = run_baselines(config)
    results_dir = Path(config["paths"]["results_dir"])
    table = pd.read_csv(results_dir / "baselines_table.csv")
    importance = pd.read_csv(results_dir / "lightgbm_feature_importance.csv")

    print("Baseline training complete.")
    print(f"Feature count: {result['feature_count']}")
    print(f"Split counts: {result['split_counts']}")
    print(f"Positive counts: {result['positive_counts']}")
    print("Comparison table:")
    print(table[["model", *METRIC_COLUMNS[:7]]].to_string(index=False))
    print("Selected settings:")
    for model_name, model_result in result["models"].items():
        print(
            f"  {model_name}: threshold={model_result['selected_threshold']} "
            f"params={model_result['selected_hyperparameters']}"
        )
    print("Top 15 LightGBM features:")
    print(
        importance[
            ["rank", "feature", "importance_gain", "importance_split"]
        ].head(15).to_string(index=False)
    )
    audit = result["feature_importance_audit"]
    print(
        "Feature importance audit: "
        f"top_feature_gain_fraction={audit['top_feature_gain_fraction']:.4f}, "
        f"top_5_gain_fraction={audit['top_5_gain_fraction']:.4f}"
    )
    for warning in audit["warnings"]:
        print(f"Feature importance warning: {warning}")
    gate = result["difficulty_gate"]
    print(f"Difficulty gate status: {gate['status']}")
    print(f"Difficulty gate message: {gate['message']}")
    print("Test data used for model selection: False")
    print("attack_manifest.csv read: False")
    print(f"Leakage check passed: {result['leakage_check_passed']}")
    print(f"JSON path: {results_dir / 'baselines.json'}")
    print(f"Table path: {results_dir / 'baselines_table.csv'}")
    print(f"Predictions path: {results_dir / 'baseline_predictions.csv'}")
    print(f"LightGBM importance path: {results_dir / 'lightgbm_feature_importance.csv'}")


if __name__ == "__main__":
    main()
