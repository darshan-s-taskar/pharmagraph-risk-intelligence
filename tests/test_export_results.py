"""Tests for final Markdown result export."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from src.evaluation.export_results import export_final_summary


RESTRICTED_TERMS = [
    "true_source_node_id",
    "node_risk_label",
    "edge_risk_label",
    "batch_authenticity",
    "is_true_source",
    "is_counterfeit",
    "attack_types",
    "inspection_priority",
    "labels_batches",
    "labels_nodes",
    "labels_edges",
    "attack_manifest",
]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_project(tmp_path: Path, *, full: bool = True) -> Path:
    """Create a tiny repository-shaped fixture with safe aggregate artifacts."""
    (tmp_path / "src").mkdir()
    _write_text(tmp_path / "AGENTS.md", "# AGENTS\n")
    _write_text(tmp_path / "config.yaml", "project:\n  name: PharmaGraph-Integrity\n")
    results = tmp_path / "results"
    results.mkdir()
    if not full:
        return tmp_path

    _write_json(
        results / "baselines.json",
        {
            "project": "PharmaGraph-Integrity",
            "task": "batch_authenticity",
            "seed": 42,
            "feature_count": 59,
            "split_counts": {"train": 3, "val": 1, "test": 1},
            "positive_counts": {"train": 1, "val": 1, "test": 1},
        },
    )
    _write_json(
        results / "gnn_sage.json",
        {
            "project": "PharmaGraph-Integrity",
            "task": "batch_authenticity",
            "seed": 42,
            "protocol": "fixture_protocol",
            "selected_threshold": 0.45,
            "selected_configuration": {
                "hidden_dim": 16,
                "num_layers": 2,
                "dropout": 0.25,
                "learning_rate": 0.01,
            },
            "test_metrics": {
                "precision": 0.75,
                "recall": 0.5,
                "f1": 0.6,
                "pr_auc": 0.4321,
                "roc_auc": 0.8765,
                "balanced_accuracy": 0.7,
            },
        },
    )
    _write_json(
        results / "comparison.json",
        {
            "project": "PharmaGraph-Integrity",
            "task": "batch_authenticity",
            "evaluation_split": "test",
            "test_batch_count": 5,
            "test_positive_count": 1,
            "best_overall_model": "GraphSAGE",
            "best_non_gnn_baseline": "LightGBM",
            "graphsage_improvement": {
                "f1_absolute": 0.1234,
                "recall_absolute": 0.2,
                "pr_auc_absolute": 0.3,
            },
            "true_source_node_id": "DO_NOT_EXPORT",
        },
    )
    _write_text(
        results / "comparison_table.csv",
        "\n".join(
            [
                "model,accuracy,precision,recall,f1,roc_auc,pr_auc,balanced_accuracy",
                "GraphSAGE,0.9,0.75,0.5,0.6,0.8765,0.4321,0.7",
                "LightGBM,0.8,0.5,0.4,0.4444,0.7,0.3,0.6",
            ]
        )
        + "\n",
    )
    _write_text(
        results / "per_attack_comparison.csv",
        "\n".join(
            [
                "attack_type,support,model,detected_count,missed_count,detection_rate,support_warning",
                "collusion,2,GraphSAGE,1,1,0.5,fixture",
            ]
        )
        + "\n",
    )
    _write_json(
        results / "localization.json",
        {
            "project": "PharmaGraph-Integrity",
            "protocol": "fixture_localization",
            "selected_profile": {"name": "balanced"},
            "test_metrics": {
                "evaluated_batch_count": 1,
                "candidate_coverage": 1.0,
                "top1_accuracy": 0.25,
                "top3_accuracy": 0.75,
                "top5_accuracy": 1.0,
                "mean_reciprocal_rank": 0.5,
                "mean_candidate_count": 8,
                "mean_true_source_rank": 1,
            },
            "random_expected_baseline": {
                "random_top1_accuracy": 0.1,
                "random_top3_accuracy": 0.3,
                "random_top5_accuracy": 0.5,
                "random_mrr": 0.2,
            },
            "improvement_over_random": {
                "localizer_minus_random_top1": 0.15,
                "localizer_minus_random_top3": 0.45,
                "localizer_minus_random_top5": 0.5,
                "localizer_minus_random_mrr": 0.3,
            },
        },
    )
    _write_json(
        results / "optimization.json",
        {
            "project": "PharmaGraph-Integrity",
            "protocol": "fixture_optimizer",
            "evaluation_split": "test",
            "test_batch_count": 5,
            "test_counterfeit_count": 1,
            "best_strategy": "GraphSAGE",
            "graphsage_improvement": {
                "normalized_auc_over_random": 0.4,
                "normalized_auc_over_fifo": 0.3,
                "normalized_auc_over_lightgbm": 0.1,
            },
        },
    )
    _write_text(
        results / "inspection_budget_summary.csv",
        "\n".join(
            [
                "strategy,normalized_interception_auc,interception_at_1_percent,interception_at_5_percent,interception_at_10_percent,interception_at_20_percent,interception_at_30_percent,budget_to_50_percent_interception,budget_to_80_percent_interception,budget_to_100_percent_interception",
                "GraphSAGE,0.9,0.1,0.5,1.0,1.0,1.0,3,4,9",
            ]
        )
        + "\n",
    )
    _write_json(
        results / "genai_generation.json",
        {
            "project": "PharmaGraph-Integrity",
            "requested_mode": "template",
            "report_count": 2,
            "llm_fallback_count": 0,
            "structural_fallback_count": 0,
        },
    )
    _write_json(
        results / "genai_eval.json",
        {
            "project": "PharmaGraph-Integrity",
            "protocol": {"verifier": "deterministic_programmatic", "llm_judge_used": False},
            "aggregate_metrics": {
                "report_count": 2,
                "total_factual_claim_count": 4,
                "total_verified_claim_count": 4,
                "total_contradicted_claim_count": 0,
                "total_unsupported_claim_count": 0,
                "macro_factual_consistency_rate": 1.0,
                "micro_factual_consistency_rate": 1.0,
                "mean_citation_coverage_rate": 1.0,
            },
            "controlled_corruption_audit": {
                "detection_rate": 1.0,
                "excluded_from_primary_metrics": True,
                "examples": [{"corrupted_claim": "hidden example should not appear"}],
            },
        },
    )
    _write_text(results / "figures" / "model_comparison.png", "fake-png")
    return tmp_path


def test_exporter_produces_final_summary(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    output = export_final_summary(project)
    assert output == project / "results" / "final_summary.md"
    assert output.exists()


def test_fixture_metric_values_appear_correctly(tmp_path: Path) -> None:
    output = export_final_summary(_make_project(tmp_path)).read_text(encoding="utf-8")
    assert "0.4321" in output
    assert "0.1234" in output
    assert "GraphSAGE" in output
    assert "`results/comparison_table.csv`" in output


def test_output_is_deterministic_across_two_runs(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    first = export_final_summary(project).read_text(encoding="utf-8")
    second = export_final_summary(project).read_text(encoding="utf-8")
    assert first == second


def test_optional_missing_artifacts_do_not_crash(tmp_path: Path) -> None:
    project = _make_project(tmp_path, full=False)
    output_path = export_final_summary(project)
    output = output_path.read_text(encoding="utf-8")
    assert "Not available" in output
    assert "final_summary.md" not in output


def test_missing_values_are_not_fabricated(tmp_path: Path) -> None:
    project = _make_project(tmp_path, full=False)
    output = export_final_summary(project).read_text(encoding="utf-8")
    assert "State-of-the-art" not in output
    assert "peer review" not in output.lower()
    assert "Not available" in output


def test_absolute_temporary_paths_are_not_leaked(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    output = export_final_summary(project).read_text(encoding="utf-8")
    assert str(tmp_path) not in output
    assert ":/" not in output.replace("http://", "").replace("https://", "")
    assert ":\\" not in output


def test_restricted_field_names_and_hidden_identities_are_not_included(tmp_path: Path) -> None:
    output = export_final_summary(_make_project(tmp_path)).read_text(encoding="utf-8").lower()
    for term in RESTRICTED_TERMS:
        assert term.lower() not in output
    assert "do_not_export" not in output
    assert "hidden example should not appear" not in output


def test_figure_paths_are_relative(tmp_path: Path) -> None:
    output = export_final_summary(_make_project(tmp_path)).read_text(encoding="utf-8")
    assert "`results/figures/model_comparison.png`" in output
    assert str(tmp_path) not in output


def test_cli_module_execution_returns_success(tmp_path: Path) -> None:
    project = _make_project(tmp_path)
    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(repo_root)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluation.export_results",
            "--project-root",
            str(project),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (project / "results" / "final_summary.md").exists()
    assert "Final summary written: results" in completed.stdout
