"""Export a final Markdown summary from frozen result artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable


NOT_AVAILABLE = "Not available"
RESTRICTED_TERMS = {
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
}


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root from this module or a supplied path."""
    if start is not None:
        root = start.resolve()
        _validate_project_root(root)
        return root
    for candidate in [Path(__file__).resolve().parents[2], *Path.cwd().resolve().parents]:
        if (candidate / "AGENTS.md").exists() and (candidate / "config.yaml").exists():
            _validate_project_root(candidate)
            return candidate
    raise FileNotFoundError("Could not locate PharmaGraph-Integrity repository root.")


def export_final_summary(project_root: Path | None = None) -> Path:
    """Write results/final_summary.md from available aggregate artifacts."""
    root = find_project_root(project_root)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    artifacts = _load_artifacts(results_dir)
    lines = build_final_summary(artifacts)
    output_path = results_dir / "final_summary.md"
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output_path


def build_final_summary(artifacts: dict[str, Any]) -> list[str]:
    """Build deterministic Markdown lines from loaded artifacts."""
    lines: list[str] = [
        "# PharmaGraph-Integrity Final Summary",
        "",
        "Source: frozen local result artifacts under `results/`.",
        "",
    ]
    _extend_context(lines, artifacts)
    _extend_model_comparison(lines, artifacts)
    _extend_per_attack(lines, artifacts)
    _extend_graphsage(lines, artifacts)
    _extend_localization(lines, artifacts)
    _extend_optimization(lines, artifacts)
    _extend_genai(lines, artifacts)
    _extend_figures(lines, artifacts)
    _extend_reproducibility(lines, artifacts)
    _extend_limitations(lines)
    _extend_provenance(lines, artifacts)
    _assert_safe_output(lines)
    return lines


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for final result export."""
    parser = argparse.ArgumentParser(description="Export final Markdown summary from frozen artifacts.")
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args(argv)
    output_path = export_final_summary(args.project_root)
    print(f"Final summary written: {output_path.relative_to(find_project_root(args.project_root))}")
    return 0


def _load_artifacts(results_dir: Path) -> dict[str, Any]:
    return {
        "baselines_json": _read_json(results_dir / "baselines.json"),
        "gnn_json": _read_json(results_dir / "gnn_sage.json"),
        "comparison_json": _read_json(results_dir / "comparison.json"),
        "comparison_table": _read_csv(results_dir / "comparison_table.csv"),
        "per_attack": _read_csv(results_dir / "per_attack_comparison.csv"),
        "localization_json": _read_json(results_dir / "localization.json"),
        "optimization_json": _read_json(results_dir / "optimization.json"),
        "inspection_summary": _read_csv(results_dir / "inspection_budget_summary.csv"),
        "genai_generation_json": _read_json(results_dir / "genai_generation.json"),
        "genai_eval_json": _read_json(results_dir / "genai_eval.json"),
        "figures": _figure_inventory(results_dir),
    }


def _extend_context(lines: list[str], artifacts: dict[str, Any]) -> None:
    comparison = artifacts["comparison_json"] or {}
    baselines = artifacts["baselines_json"] or {}
    gnn = artifacts["gnn_json"] or {}
    lines.extend(
        [
            "## Project and Evaluation Context",
            "",
            "Source artifacts: `results/comparison.json`, `results/baselines.json`, `results/gnn_sage.json`.",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Project | {_safe_cell(_first_available(comparison.get('project'), baselines.get('project'), gnn.get('project')))} |",
            f"| Task | {_safe_cell(_public_task_label(_first_available(comparison.get('task'), baselines.get('task'), gnn.get('task'))))} |",
            f"| Evaluation split | {_safe_cell(comparison.get('evaluation_split', NOT_AVAILABLE))} |",
            f"| Test batch count | {_safe_cell(comparison.get('test_batch_count', NOT_AVAILABLE))} |",
            f"| Test positive count | {_safe_cell(comparison.get('test_positive_count', NOT_AVAILABLE))} |",
            f"| Baseline feature count | {_safe_cell(baselines.get('feature_count', NOT_AVAILABLE))} |",
            f"| Project seed | {_safe_cell(_first_available(baselines.get('seed'), gnn.get('seed')))} |",
            "",
            "This benchmark is synthetic and the prototype is CPU-only. The summary is not evidence of production readiness or real-world validation.",
            "",
        ]
    )


def _extend_model_comparison(lines: list[str], artifacts: dict[str, Any]) -> None:
    rows = artifacts["comparison_table"]
    comparison = artifacts["comparison_json"] or {}
    lines.extend(["## Risk-Detection Model Comparison", "", "Source artifact: `results/comparison_table.csv`.", ""])
    if not rows:
        lines.extend([NOT_AVAILABLE, ""])
        return
    columns = ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "balanced_accuracy"]
    _extend_table(lines, columns, rows)
    lines.extend(
        [
            "",
            "Source artifact: `results/comparison.json`.",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Best overall model | {_safe_cell(comparison.get('best_overall_model', NOT_AVAILABLE))} |",
            f"| Strongest non-GNN baseline | {_safe_cell(comparison.get('best_non_gnn_baseline', NOT_AVAILABLE))} |",
            f"| GraphSAGE F1 absolute difference | {_safe_cell(_nested(comparison, 'graphsage_improvement', 'f1_absolute'))} |",
            f"| GraphSAGE recall absolute difference | {_safe_cell(_nested(comparison, 'graphsage_improvement', 'recall_absolute'))} |",
            f"| GraphSAGE PR-AUC absolute difference | {_safe_cell(_nested(comparison, 'graphsage_improvement', 'pr_auc_absolute'))} |",
            "",
        ]
    )


def _extend_per_attack(lines: list[str], artifacts: dict[str, Any]) -> None:
    rows = artifacts["per_attack"]
    lines.extend(["## Per-Attack Comparison", "", "Source artifact: `results/per_attack_comparison.csv`.", ""])
    if not rows:
        lines.extend([NOT_AVAILABLE, ""])
        return
    model_order = {"GraphSAGE": 0, "LightGBM": 1, "Random Forest": 2, "Rules Only": 3, "Majority": 4}
    safe_rows = sorted(
        rows,
        key=lambda row: (str(row.get("attack_type", "")), model_order.get(str(row.get("model", "")), 99)),
    )
    columns = ["attack_type", "support", "model", "detected_count", "missed_count", "detection_rate", "support_warning"]
    _extend_table(lines, columns, safe_rows)
    lines.append("")


def _extend_graphsage(lines: list[str], artifacts: dict[str, Any]) -> None:
    gnn = artifacts["gnn_json"] or {}
    lines.extend(["## GraphSAGE Evaluation", "", "Source artifact: `results/gnn_sage.json`.", ""])
    config = gnn.get("selected_configuration") if isinstance(gnn.get("selected_configuration"), dict) else {}
    metrics = gnn.get("test_metrics") if isinstance(gnn.get("test_metrics"), dict) else {}
    rows = [
        ("Protocol", gnn.get("protocol", NOT_AVAILABLE)),
        ("Selected threshold", gnn.get("selected_threshold", NOT_AVAILABLE)),
        ("Hidden dimension", config.get("hidden_dim", NOT_AVAILABLE)),
        ("Layers", config.get("num_layers", NOT_AVAILABLE)),
        ("Dropout", config.get("dropout", NOT_AVAILABLE)),
        ("Learning rate", config.get("learning_rate", NOT_AVAILABLE)),
        ("Precision", metrics.get("precision", NOT_AVAILABLE)),
        ("Recall", metrics.get("recall", NOT_AVAILABLE)),
        ("F1", metrics.get("f1", NOT_AVAILABLE)),
        ("PR-AUC", metrics.get("pr_auc", NOT_AVAILABLE)),
        ("ROC-AUC", metrics.get("roc_auc", NOT_AVAILABLE)),
        ("Balanced accuracy", metrics.get("balanced_accuracy", NOT_AVAILABLE)),
    ]
    _extend_key_value_table(lines, rows)
    lines.append("")


def _extend_localization(lines: list[str], artifacts: dict[str, Any]) -> None:
    data = artifacts["localization_json"] or {}
    profile = data.get("selected_profile") if isinstance(data.get("selected_profile"), dict) else {}
    metrics = data.get("test_metrics") if isinstance(data.get("test_metrics"), dict) else {}
    random = data.get("random_expected_baseline") if isinstance(data.get("random_expected_baseline"), dict) else {}
    improvement = data.get("improvement_over_random") if isinstance(data.get("improvement_over_random"), dict) else {}
    lines.extend(["## Source-Localization Evaluation", "", "Source artifact: `results/localization.json`.", ""])
    rows = [
        ("Protocol", data.get("protocol", NOT_AVAILABLE)),
        ("Selected profile", profile.get("name", NOT_AVAILABLE)),
        ("Evaluated batch count", metrics.get("evaluated_batch_count", NOT_AVAILABLE)),
        ("Candidate coverage", metrics.get("candidate_coverage", NOT_AVAILABLE)),
        ("Top-1 accuracy", metrics.get("top1_accuracy", NOT_AVAILABLE)),
        ("Top-3 accuracy", metrics.get("top3_accuracy", NOT_AVAILABLE)),
        ("Top-5 accuracy", metrics.get("top5_accuracy", NOT_AVAILABLE)),
        ("MRR", metrics.get("mean_reciprocal_rank", NOT_AVAILABLE)),
        ("Mean candidate count", metrics.get("mean_candidate_count", NOT_AVAILABLE)),
        ("Expected random Top-1", random.get("random_top1_accuracy", NOT_AVAILABLE)),
        ("Expected random Top-3", random.get("random_top3_accuracy", NOT_AVAILABLE)),
        ("Expected random Top-5", random.get("random_top5_accuracy", NOT_AVAILABLE)),
        ("Expected random MRR", random.get("random_mrr", NOT_AVAILABLE)),
        ("Top-1 difference over random", improvement.get("localizer_minus_random_top1", NOT_AVAILABLE)),
        ("Top-3 difference over random", improvement.get("localizer_minus_random_top3", NOT_AVAILABLE)),
        ("Top-5 difference over random", improvement.get("localizer_minus_random_top5", NOT_AVAILABLE)),
        ("MRR difference over random", improvement.get("localizer_minus_random_mrr", NOT_AVAILABLE)),
    ]
    _extend_key_value_table(lines, rows)
    lines.append("")


def _extend_optimization(lines: list[str], artifacts: dict[str, Any]) -> None:
    data = artifacts["optimization_json"] or {}
    rows = artifacts["inspection_summary"]
    lines.extend(["## Inspection-Budget Optimization", "", "Source artifacts: `results/optimization.json`, `results/inspection_budget_summary.csv`.", ""])
    _extend_key_value_table(
        lines,
        [
            ("Protocol", data.get("protocol", NOT_AVAILABLE)),
            ("Evaluation split", data.get("evaluation_split", NOT_AVAILABLE)),
            ("Test batch count", data.get("test_batch_count", NOT_AVAILABLE)),
            ("Test positive count", data.get("test_counterfeit_count", NOT_AVAILABLE)),
            ("Best strategy", data.get("best_strategy", NOT_AVAILABLE)),
            ("GraphSAGE normalized AUC over random", _nested(data, "graphsage_improvement", "normalized_auc_over_random")),
            ("GraphSAGE normalized AUC over FIFO", _nested(data, "graphsage_improvement", "normalized_auc_over_fifo")),
            ("GraphSAGE normalized AUC over LightGBM", _nested(data, "graphsage_improvement", "normalized_auc_over_lightgbm")),
        ],
    )
    lines.append("")
    if rows:
        columns = [
            "strategy",
            "normalized_interception_auc",
            "interception_at_1_percent",
            "interception_at_5_percent",
            "interception_at_10_percent",
            "interception_at_20_percent",
            "interception_at_30_percent",
            "budget_to_50_percent_interception",
            "budget_to_80_percent_interception",
            "budget_to_100_percent_interception",
        ]
        _extend_table(lines, columns, rows)
    else:
        lines.append(NOT_AVAILABLE)
    lines.append("")


def _extend_genai(lines: list[str], artifacts: dict[str, Any]) -> None:
    generation = artifacts["genai_generation_json"] or {}
    evaluation = artifacts["genai_eval_json"] or {}
    aggregate = evaluation.get("aggregate_metrics") if isinstance(evaluation.get("aggregate_metrics"), dict) else {}
    protocol = evaluation.get("protocol") if isinstance(evaluation.get("protocol"), dict) else {}
    audit = evaluation.get("controlled_corruption_audit") if isinstance(evaluation.get("controlled_corruption_audit"), dict) else {}
    lines.extend(
        [
            "## GenAI Generation and Consistency Evaluation",
            "",
            "Source artifacts: `results/genai_generation.json`, `results/genai_eval.json`.",
            "",
        ]
    )
    rows = [
        ("Generation mode", generation.get("requested_mode", NOT_AVAILABLE)),
        ("Generated report count", generation.get("report_count", NOT_AVAILABLE)),
        ("LLM fallback count", generation.get("llm_fallback_count", NOT_AVAILABLE)),
        ("Structural fallback count", generation.get("structural_fallback_count", NOT_AVAILABLE)),
        ("Verifier", protocol.get("verifier", NOT_AVAILABLE)),
        ("LLM judge used", protocol.get("llm_judge_used", NOT_AVAILABLE)),
        ("Evaluated report count", aggregate.get("report_count", NOT_AVAILABLE)),
        ("Total factual claims", aggregate.get("total_factual_claim_count", NOT_AVAILABLE)),
        ("Verified factual claims", aggregate.get("total_verified_claim_count", NOT_AVAILABLE)),
        ("Contradicted factual claims", aggregate.get("total_contradicted_claim_count", NOT_AVAILABLE)),
        ("Unsupported factual claims", aggregate.get("total_unsupported_claim_count", NOT_AVAILABLE)),
        ("Macro factual consistency", aggregate.get("macro_factual_consistency_rate", NOT_AVAILABLE)),
        ("Micro factual consistency", aggregate.get("micro_factual_consistency_rate", NOT_AVAILABLE)),
        ("Mean citation coverage", aggregate.get("mean_citation_coverage_rate", NOT_AVAILABLE)),
        ("Controlled corruption detection rate", audit.get("detection_rate", NOT_AVAILABLE)),
        ("Controlled corruptions excluded from primary metrics", audit.get("excluded_from_primary_metrics", NOT_AVAILABLE)),
    ]
    _extend_key_value_table(lines, rows)
    lines.extend(
        [
            "",
            "Template-mode consistency validates the grounding and checking pipeline. It is not evidence that unrestricted provider-generated LLM reports are hallucination-free.",
            "",
        ]
    )


def _extend_figures(lines: list[str], artifacts: dict[str, Any]) -> None:
    figures = artifacts["figures"]
    lines.extend(["## Available Figure Inventory", "", "Source artifact directory: `results/figures/`.", ""])
    if not figures:
        lines.extend([NOT_AVAILABLE, ""])
        return
    lines.extend(["| Figure | Size bytes |", "|---|---:|"])
    for figure in figures:
        lines.append(f"| `{_safe_cell(figure['path'])}` | {_safe_cell(figure['size_bytes'])} |")
    lines.append("")


def _extend_reproducibility(lines: list[str], artifacts: dict[str, Any]) -> None:
    baselines = artifacts["baselines_json"] or {}
    gnn = artifacts["gnn_json"] or {}
    comparison = artifacts["comparison_json"] or {}
    localization = artifacts["localization_json"] or {}
    optimization = artifacts["optimization_json"] or {}
    genai_eval = artifacts["genai_eval_json"] or {}
    lines.extend(["## Reproducibility Information", "", "Source artifacts: aggregate JSON files under `results/`.", ""])
    rows = [
        ("Project seed", _first_available(baselines.get("seed"), gnn.get("seed"), localization.get("seed"), optimization.get("seed"))),
        ("Train split count", _nested(baselines, "split_counts", "train")),
        ("Validation split count", _nested(baselines, "split_counts", "val")),
        ("Test split count", _nested(baselines, "split_counts", "test")),
        ("Train positive count", _nested(baselines, "positive_counts", "train")),
        ("Validation positive count", _nested(baselines, "positive_counts", "val")),
        ("Test positive count", _nested(baselines, "positive_counts", "test")),
        ("Comparison test-only evaluation", _nested(comparison, "quality_checks", "test_only_evaluation")),
        ("Comparison models retrained", _nested(comparison, "quality_checks", "models_retrained")),
        ("Localization test used for profile selection", _nested(localization, "quality_checks", "test_used_for_profile_selection")),
        ("Optimization thresholds changed", _nested(optimization, "quality_checks", "thresholds_changed")),
        ("Consistency LLM used as verifier", _nested(genai_eval, "quality_checks", "llm_used_as_verifier")),
    ]
    _extend_key_value_table(lines, rows)
    lines.append("")


def _extend_limitations(lines: list[str]) -> None:
    lines.extend(
        [
            "## Limitations and Safety Interpretation",
            "",
            "- The benchmark and all data are synthetic.",
            "- The prototype is CPU-only and local.",
            "- The current results represent one frozen prototype run.",
            "- Risk scores are prioritization signals, not proof of counterfeit activity.",
            "- Source rankings are investigative leads, not proof of misconduct or source responsibility.",
            "- The summary does not claim publication status, patent status, production readiness, real-world validation, state-of-the-art performance, or universal superiority.",
            "",
        ]
    )


def _extend_provenance(lines: list[str], artifacts: dict[str, Any]) -> None:
    lines.extend(["## Artifact Provenance", "", "| Artifact | Status |", "|---|---|"])
    provenance = [
        ("results/baselines.json", artifacts["baselines_json"]),
        ("results/gnn_sage.json", artifacts["gnn_json"]),
        ("results/comparison.json", artifacts["comparison_json"]),
        ("results/comparison_table.csv", artifacts["comparison_table"]),
        ("results/per_attack_comparison.csv", artifacts["per_attack"]),
        ("results/localization.json", artifacts["localization_json"]),
        ("results/optimization.json", artifacts["optimization_json"]),
        ("results/inspection_budget_summary.csv", artifacts["inspection_summary"]),
        ("results/genai_generation.json", artifacts["genai_generation_json"]),
        ("results/genai_eval.json", artifacts["genai_eval_json"]),
        ("results/figures/", artifacts["figures"]),
    ]
    for path, value in provenance:
        status = "Available" if value else NOT_AVAILABLE
        lines.append(f"| `{path}` | {status} |")
    lines.append("")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _figure_inventory(results_dir: Path) -> list[dict[str, Any]]:
    figures_dir = results_dir / "figures"
    if not figures_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(figures_dir.glob("*.png"), key=lambda item: item.as_posix()):
        records.append(
            {
                "path": path.relative_to(results_dir.parent).as_posix(),
                "size_bytes": path.stat().st_size,
            }
        )
    return records


def _extend_table(lines: list[str], columns: list[str], rows: list[dict[str, Any]]) -> None:
    available_columns = [column for column in columns if any(column in row for row in rows)]
    if not available_columns:
        lines.append(NOT_AVAILABLE)
        return
    labels = [_label(column) for column in available_columns]
    lines.append("| " + " | ".join(labels) + " |")
    lines.append("|" + "|".join("---" for _ in labels) + "|")
    for row in rows:
        values = [_safe_cell(row.get(column, NOT_AVAILABLE)) for column in available_columns]
        lines.append("| " + " | ".join(values) + " |")


def _extend_key_value_table(lines: list[str], rows: Iterable[tuple[str, Any]]) -> None:
    lines.extend(["| Metric | Value |", "|---|---|"])
    for key, value in rows:
        lines.append(f"| {_safe_cell(key)} | {_safe_cell(value)} |")


def _safe_cell(value: Any) -> str:
    text = _format_value(value)
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _format_value(value: Any) -> str:
    if value is None:
        return NOT_AVAILABLE
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return NOT_AVAILABLE
        return f"{value:.4f}"
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return NOT_AVAILABLE
    try:
        number = float(text)
    except ValueError:
        return text
    if math.isnan(number) or math.isinf(number):
        return NOT_AVAILABLE
    if any(character in text for character in [".", "e", "E"]):
        return f"{number:.4f}"
    return text


def _label(column: str) -> str:
    return column.replace("_", " ").title()


def _nested(data: dict[str, Any], *keys: str) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return NOT_AVAILABLE
        current = current[key]
    return current


def _first_available(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return NOT_AVAILABLE


def _public_task_label(value: Any) -> str:
    """Return a safe public label for an internal task identifier."""
    text = _format_value(value)
    if text == "batch_authenticity":
        return "batch authenticity"
    if text == "counterfeit_source_localization":
        return "counterfeit source localization"
    if text == "inspection_budget_optimization":
        return "inspection budget optimization"
    return text.replace("_", " ")


def _validate_project_root(root: Path) -> None:
    missing = [name for name in ["AGENTS.md", "config.yaml", "src"] if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(f"Invalid project root; missing: {', '.join(missing)}")


def _assert_safe_output(lines: list[str]) -> None:
    text = "\n".join(lines).lower()
    leaked = sorted(term for term in RESTRICTED_TERMS if term.lower() in text)
    if leaked:
        raise ValueError(f"Final summary contains restricted terms: {leaked}")
    if ":\\" in text or "/users/" in text:
        raise ValueError("Final summary appears to contain an absolute local path.")


if __name__ == "__main__":
    raise SystemExit(main())
