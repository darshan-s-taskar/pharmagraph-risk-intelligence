"""CLI for Day 9 GraphSAGE batch-authenticity training."""

from __future__ import annotations

from src.config import load_config
from src.models.gnn import run_graphsage


def main() -> None:
    """Train and evaluate the Day 9 GraphSAGE classifier."""
    config = load_config()
    result = run_graphsage(config)

    print("GraphSAGE training complete.")
    print(f"Device: {result['device']}")
    print(f"Graph: {result['graph']}")
    print(f"Split counts: {result['split_counts']}")
    print(f"Positive counts: {result['positive_counts']}")
    print(f"Training pos_weight: {result['pos_weight']:.4f}")
    print("Candidate validation summaries:")
    for summary in result["candidate_validation_summary"]:
        metrics = summary["validation_metrics"]
        print(
            "  "
            f"config={summary['configuration']} "
            f"best_epoch={summary['best_epoch']} "
            f"threshold={summary['selected_threshold']} "
            f"f1={metrics['f1']:.4f} "
            f"pr_auc={metrics['pr_auc']:.4f} "
            f"recall={metrics['recall']:.4f}"
        )
    print(f"Selected configuration: {result['selected_configuration']}")
    print(f"Best epoch: {result['best_epoch']}")
    print(f"Selected threshold: {result['selected_threshold']}")
    print(f"Validation metrics: {result['validation_metrics']}")
    print(f"Test metrics: {result['test_metrics']}")
    print(f"Training time seconds: {result['training_time_seconds']:.3f}")
    print(f"Prediction shape: {result['prediction_shape']}")
    print(f"Embedding shape: {result['embedding_shape']}")
    print(f"JSON path: {result['output_paths']['json']}")
    print(f"Predictions path: {result['output_paths']['predictions']}")
    print(f"Risk scores path: {result['output_paths']['risk_scores']}")
    print(f"History path: {result['output_paths']['history']}")
    print(f"Checkpoint path: {result['output_paths']['checkpoint']}")
    print(f"Embeddings path: {result['output_paths']['embeddings']}")
    print(f"Test used for selection: {result['test_used_for_model_selection']}")
    print(f"attack_manifest.csv read: {result['attack_manifest_read']}")
    print(f"Leakage check passed: {result['label_leakage_check_passed']}")


if __name__ == "__main__":
    main()
