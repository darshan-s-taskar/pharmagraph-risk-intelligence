"""Risk-based inspection-budget optimization from frozen model scores."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config


STRATEGY_ORDER = ["GraphSAGE", "LightGBM", "FIFO", "Random Expected"]
AUC_TOLERANCE = 1e-9
GROUND_TRUTH_FORBIDDEN = {
    "y_true",
    "batch_authenticity",
    "true_source_node_id",
    "attack_types",
    "inspection_priority",
    "node_risk_label",
    "edge_risk_label",
    "is_counterfeit",
}
LIMITATIONS = [
    "Synthetic dataset",
    "Single prototype seed",
    "Only 20 counterfeit test batches",
    "Inspection costs are assumed equal for every batch",
    "Random strategy is represented by its analytical expected performance",
    "Multi-seed evaluation remains for the paper phase",
]


def load_inspection_inputs(config: dict[str, Any]) -> dict[str, Any]:
    """Load frozen prediction scores and post-hoc labels for inspection analysis."""
    data_dir = Path(config["paths"]["data_dir"])
    results_dir = Path(config["paths"]["results_dir"])
    paths = {
        "gnn_predictions": results_dir / "gnn_sage_predictions.csv",
        "baseline_predictions": results_dir / "baseline_predictions.csv",
        "batch_splits": data_dir / "batch_splits.csv",
        "labels_batches": data_dir / "labels_batches.csv",
        "events": data_dir / "events.csv",
        "batch_risk_scores": data_dir / "batch_risk_scores.csv",
    }
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required inspection input not found ({name}): {path}")
    optional = {
        "gnn_json": results_dir / "gnn_sage.json",
        "baselines_json": results_dir / "baselines.json",
    }
    return {
        "gnn_predictions": pd.read_csv(paths["gnn_predictions"]),
        "baseline_predictions": pd.read_csv(paths["baseline_predictions"]),
        "batch_splits": pd.read_csv(paths["batch_splits"]),
        "labels_batches": pd.read_csv(
            paths["labels_batches"],
            usecols=["batch_id", "batch_authenticity"],
        ),
        "events": pd.read_csv(paths["events"]),
        "batch_risk_scores": pd.read_csv(paths["batch_risk_scores"]),
        "gnn_json": json.loads(optional["gnn_json"].read_text(encoding="utf-8"))
        if optional["gnn_json"].exists()
        else {},
        "baselines_json": json.loads(optional["baselines_json"].read_text(encoding="utf-8"))
        if optional["baselines_json"].exists()
        else {},
    }


def validate_optimizer_config(config: dict[str, Any]) -> None:
    """Validate optimizer budget settings."""
    optimizer = config["optimizer"]
    budget = optimizer["budget_percentages"]
    if int(budget["start"]) < 1:
        raise ValueError("optimizer.budget_percentages.start must be at least 1.")
    if int(budget["stop"]) > 100:
        raise ValueError("optimizer.budget_percentages.stop must be at most 100.")
    if int(budget["start"]) > int(budget["stop"]):
        raise ValueError("optimizer.budget_percentages.start must be <= stop.")
    if int(budget["step"]) < 1:
        raise ValueError("optimizer.budget_percentages.step must be at least 1.")
    if int(optimizer["default_inspection_budget"]) <= 0:
        raise ValueError("optimizer.default_inspection_budget must be positive.")


def validate_inspection_inputs(inputs: dict[str, Any]) -> None:
    """Validate saved-score alignment and post-hoc label consistency."""
    gnn = inputs["gnn_predictions"]
    baseline = inputs["baseline_predictions"]
    splits = inputs["batch_splits"]
    labels = inputs["labels_batches"]
    events = inputs["events"]
    risk_scores = inputs["batch_risk_scores"]

    for name, dataframe in [
        ("gnn_predictions", gnn),
        ("baseline_predictions", baseline),
        ("batch_splits", splits),
        ("labels_batches", labels),
        ("batch_risk_scores", risk_scores),
    ]:
        if "batch_id" not in dataframe.columns:
            raise ValueError(f"{name} must contain batch_id.")
        if dataframe["batch_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate batch_id values.")

    required_columns = {
        "gnn_predictions": ["split", "y_true", "gnn_probability", "gnn_prediction"],
        "baseline_predictions": ["split", "y_true", "lightgbm_probability", "lightgbm_prediction"],
        "batch_splits": ["split"],
        "labels_batches": ["batch_authenticity"],
        "events": ["batch_id", "timestamp"],
        "batch_risk_scores": ["split", "gnn_risk_score", "gnn_prediction"],
    }
    for name, columns in required_columns.items():
        _require_columns(inputs[name], name, columns)

    gnn_ids = set(gnn["batch_id"])
    baseline_ids = set(baseline["batch_id"])
    split_ids = set(splits["batch_id"])
    label_ids = set(labels["batch_id"])
    risk_ids = set(risk_scores["batch_id"])
    if gnn_ids != baseline_ids:
        raise ValueError("GraphSAGE and baseline prediction batch IDs must match.")
    if gnn_ids != split_ids:
        raise ValueError("batch_splits.csv must agree with prediction batch IDs.")
    if gnn_ids != label_ids:
        raise ValueError("labels_batches.csv must agree with prediction batch IDs.")
    if gnn_ids != risk_ids:
        raise ValueError("batch_risk_scores must agree with prediction batch IDs.")

    gnn_indexed = gnn.set_index("batch_id")
    baseline_indexed = baseline.set_index("batch_id")
    split_indexed = splits.set_index("batch_id")
    labels_indexed = labels.set_index("batch_id")
    if not gnn_indexed["split"].equals(baseline_indexed.loc[gnn_indexed.index, "split"]):
        raise ValueError("Split mismatch between GraphSAGE and baseline predictions.")
    if not gnn_indexed["y_true"].equals(baseline_indexed.loc[gnn_indexed.index, "y_true"]):
        raise ValueError("y_true mismatch between GraphSAGE and baseline predictions.")
    if not gnn_indexed["split"].equals(split_indexed.loc[gnn_indexed.index, "split"]):
        raise ValueError("batch_splits.csv disagrees with prediction split values.")

    _validate_probability(gnn, "gnn_probability")
    _validate_probability(baseline, "lightgbm_probability")
    _validate_probability(risk_scores, "gnn_risk_score")
    for frame_name, frame, column in [
        ("gnn_predictions", gnn, "gnn_prediction"),
        ("baseline_predictions", baseline, "lightgbm_prediction"),
        ("batch_risk_scores", risk_scores, "gnn_prediction"),
    ]:
        if not set(frame[column]).issubset({0, 1}):
            raise ValueError(f"{frame_name}.{column} must contain only 0 and 1.")

    mapped = labels_indexed.loc[gnn_indexed.index, "batch_authenticity"].map(
        {"genuine": 0, "counterfeit": 1}
    )
    if mapped.isna().any():
        raise ValueError("batch_authenticity must be genuine or counterfeit.")
    if not mapped.astype(int).equals(gnn_indexed["y_true"].astype(int)):
        raise ValueError("Saved y_true disagrees with batch_authenticity.")

    test_ids = set(gnn.loc[gnn["split"] == "test", "batch_id"])
    if test_ids != set(baseline.loc[baseline["split"] == "test", "batch_id"]):
        raise ValueError("Test batch IDs must match across predictions.")
    event_counts = events.groupby("batch_id").size()
    missing_events = [batch_id for batch_id in test_ids if event_counts.get(batch_id, 0) <= 0]
    if missing_events:
        raise ValueError(f"Every test batch must have events; missing: {missing_events[:5]}")
    timestamps = pd.to_datetime(events.loc[events["batch_id"].isin(test_ids), "timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("All FIFO event timestamps for test batches must be parseable.")


def build_test_evaluation_table(inputs: dict[str, Any]) -> pd.DataFrame:
    """Build test-only table after rankings are fixed-score-ready."""
    gnn = inputs["gnn_predictions"][
        ["batch_id", "split", "y_true", "gnn_probability", "gnn_prediction"]
    ].copy()
    baseline = inputs["baseline_predictions"][
        ["batch_id", "lightgbm_probability", "lightgbm_prediction"]
    ].copy()
    merged = gnn.merge(baseline, on="batch_id", validate="one_to_one")
    test = merged.loc[merged["split"] == "test"].copy()
    if test.empty:
        raise ValueError("Formal inspection evaluation requires test rows.")
    return test.sort_values("batch_id").reset_index(drop=True)


def rank_graphsage(test_df: pd.DataFrame) -> pd.DataFrame:
    """Rank test batches by frozen GraphSAGE probability descending."""
    return _rank_by_score(test_df, "gnn_probability", "GraphSAGE")


def rank_lightgbm(test_df: pd.DataFrame) -> pd.DataFrame:
    """Rank test batches by frozen LightGBM probability descending."""
    return _rank_by_score(test_df, "lightgbm_probability", "LightGBM")


def rank_fifo(test_df: pd.DataFrame, events_df: pd.DataFrame) -> pd.DataFrame:
    """Rank test batches by earliest event timestamp, then batch_id."""
    earliest = (
        events_df.loc[events_df["batch_id"].isin(test_df["batch_id"])]
        .assign(timestamp=lambda frame: pd.to_datetime(frame["timestamp"], errors="coerce"))
        .groupby("batch_id", as_index=False)["timestamp"]
        .min()
        .rename(columns={"timestamp": "fifo_timestamp"})
    )
    if earliest["fifo_timestamp"].isna().any():
        raise ValueError("FIFO timestamps must be parseable.")
    ranked = test_df.merge(earliest, on="batch_id", validate="one_to_one")
    ranked = ranked.sort_values(["fifo_timestamp", "batch_id"], ascending=[True, True]).reset_index(drop=True)
    ranked["inspection_rank"] = np.arange(1, len(ranked) + 1)
    ranked["strategy"] = "FIFO"
    ranked["score"] = -ranked["fifo_timestamp"].astype("int64")
    return _remove_ground_truth_columns(ranked)


def build_budget_schedule(
    total_batches: int,
    start: int,
    stop: int,
    step: int,
) -> pd.DataFrame:
    """Convert budget percentages into unique inspection counts."""
    rows: list[dict[str, int]] = []
    seen_counts: set[int] = set()
    for percentage in range(int(start), int(stop) + 1, int(step)):
        count = max(1, min(int(total_batches), int(math.ceil((percentage / 100.0) * total_batches))))
        if count in seen_counts:
            continue
        seen_counts.add(count)
        rows.append({"budget_percentage": int(percentage), "budget_count": count})
    return pd.DataFrame(rows)


def evaluate_ranked_strategy(
    ranked_df: pd.DataFrame,
    budget_schedule_df: pd.DataFrame,
    strategy_name: str,
) -> pd.DataFrame:
    """Evaluate intercepted counterfeit count for one fixed ranking."""
    total_batches = int(len(ranked_df))
    total_counterfeit = int(ranked_df["y_true"].sum())
    rows: list[dict[str, Any]] = []
    for budget in budget_schedule_df.to_dict("records"):
        k = int(budget["budget_count"])
        selected = ranked_df.head(k)
        intercepted = float(selected["y_true"].sum())
        random_rate = k / total_batches if total_batches else 0.0
        interception_rate = intercepted / total_counterfeit if total_counterfeit else 0.0
        rows.append(
            {
                "strategy": strategy_name,
                "budget_percentage": int(budget["budget_percentage"]),
                "budget_count": k,
                "total_test_batches": total_batches,
                "total_counterfeit_batches": total_counterfeit,
                "intercepted_counterfeit_count": intercepted,
                "missed_counterfeit_count": float(total_counterfeit - intercepted),
                "interception_rate": float(interception_rate),
                "precision_at_k": float(intercepted / k) if k else 0.0,
                "false_inspection_count": float(k - intercepted),
                "lift_vs_random": float(interception_rate / random_rate) if random_rate else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_expected_random_curve(
    total_batches: int,
    total_counterfeit: int,
    budget_schedule_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build analytical expected-random inspection curve."""
    rows: list[dict[str, Any]] = []
    prevalence = total_counterfeit / total_batches if total_batches else 0.0
    for budget in budget_schedule_df.to_dict("records"):
        k = int(budget["budget_count"])
        expected_intercepted = float(total_counterfeit * (k / total_batches)) if total_batches else 0.0
        expected_rate = float(k / total_batches) if total_batches else 0.0
        rows.append(
            {
                "strategy": "Random Expected",
                "budget_percentage": int(budget["budget_percentage"]),
                "budget_count": k,
                "total_test_batches": int(total_batches),
                "total_counterfeit_batches": int(total_counterfeit),
                "intercepted_counterfeit_count": expected_intercepted,
                "missed_counterfeit_count": float(total_counterfeit - expected_intercepted),
                "interception_rate": expected_rate,
                "precision_at_k": float(prevalence),
                "false_inspection_count": float(k - expected_intercepted),
                "lift_vs_random": 1.0,
            }
        )
    return pd.DataFrame(rows)


def calculate_curve_summary(curve_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate curve-level summary metrics for each strategy."""
    rows: list[dict[str, Any]] = []
    for strategy, group in curve_df.groupby("strategy", sort=False):
        ordered = group.sort_values("budget_percentage")
        partial_auc, normalized_auc = _calculate_interception_auc(ordered)
        row: dict[str, Any] = {
            "strategy": strategy,
            "partial_interception_auc": partial_auc,
            "normalized_interception_auc": normalized_auc,
        }
        for percentage in [1, 5, 10, 20, 30]:
            row[f"interception_at_{percentage}_percent"] = _value_at_percentage(
                ordered,
                percentage,
                "interception_rate",
            )
        for target in [0.5, 0.8, 1.0]:
            reached = ordered.loc[ordered["interception_rate"] >= target, "budget_percentage"]
            row[f"budget_to_{int(target * 100)}_percent_interception"] = (
                None if reached.empty else int(reached.iloc[0])
            )
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["_order"] = summary["strategy"].map({name: i for i, name in enumerate(STRATEGY_ORDER)})
    return summary.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def build_operational_inspection_plan(
    risk_scores_df: pd.DataFrame,
    default_budget: int,
) -> pd.DataFrame:
    """Create all-batch GraphSAGE risk inspection plan without ground truth."""
    required = ["batch_id", "split", "gnn_risk_score", "gnn_prediction"]
    _require_columns(risk_scores_df, "batch_risk_scores", required)
    plan = risk_scores_df[required].copy()
    plan = plan.sort_values(["gnn_risk_score", "batch_id"], ascending=[False, True]).reset_index(drop=True)
    plan.insert(0, "inspection_rank", np.arange(1, len(plan) + 1))
    selected_count = min(int(default_budget), len(plan))
    plan["selected_under_default_budget"] = plan["inspection_rank"] <= selected_count
    leaked = GROUND_TRUTH_FORBIDDEN.intersection(plan.columns)
    if leaked:
        raise ValueError(f"Operational inspection plan contains ground truth fields: {sorted(leaked)}")
    return plan


def generate_optimization_conclusion(
    summary_df: pd.DataFrame,
    curve_df: pd.DataFrame,
) -> str:
    """Generate cautious conclusion from saved-score budget curves."""
    best_strategy = determine_best_strategy(summary_df)
    if best_strategy == "GraphSAGE":
        return (
            "Ranking batches by GraphSAGE risk intercepted a larger share of counterfeit "
            "batches under limited budgets than random or FIFO inspection. This "
            "demonstrates the operational value of risk-based inspection prioritization "
            "in the synthetic test network."
        )
    return (
        f"{best_strategy} achieved the strongest descriptive budget curve on this "
        "test split. Results should be reported without changing saved model scores "
        "or thresholds based on test performance."
    )


def run_inspection_optimization(config: dict[str, Any]) -> dict[str, Any]:
    """Run fixed-score inspection-budget evaluation and save artifacts."""
    validate_optimizer_config(config)
    inputs = load_inspection_inputs(config)
    validate_inspection_inputs(inputs)
    evaluation_table = build_test_evaluation_table(inputs)
    optimizer = config["optimizer"]
    schedule = build_budget_schedule(
        len(evaluation_table),
        int(optimizer["budget_percentages"]["start"]),
        int(optimizer["budget_percentages"]["stop"]),
        int(optimizer["budget_percentages"]["step"]),
    )
    ranking_table = _remove_ground_truth_columns(evaluation_table)
    gnn_ranked = _attach_evaluation_labels(rank_graphsage(ranking_table), evaluation_table)
    lgbm_ranked = _attach_evaluation_labels(rank_lightgbm(ranking_table), evaluation_table)
    fifo_ranked = _attach_evaluation_labels(rank_fifo(ranking_table, inputs["events"]), evaluation_table)
    gnn_curve = evaluate_ranked_strategy(gnn_ranked, schedule, "GraphSAGE")
    lgbm_curve = evaluate_ranked_strategy(lgbm_ranked, schedule, "LightGBM")
    fifo_curve = evaluate_ranked_strategy(fifo_ranked, schedule, "FIFO")
    random_curve = build_expected_random_curve(
        len(evaluation_table),
        int(evaluation_table["y_true"].sum()),
        schedule,
    )
    curve = pd.concat([gnn_curve, lgbm_curve, fifo_curve, random_curve], ignore_index=True)
    curve["_strategy_order"] = curve["strategy"].map({name: i for i, name in enumerate(STRATEGY_ORDER)})
    curve = curve.sort_values(["budget_percentage", "_strategy_order"]).drop(columns="_strategy_order").reset_index(drop=True)
    summary = calculate_curve_summary(curve)
    best_strategy = determine_best_strategy(summary)
    plan = build_operational_inspection_plan(
        inputs["batch_risk_scores"],
        int(optimizer["default_inspection_budget"]),
    )
    conclusion = generate_optimization_conclusion(summary, curve)
    outputs = {key: str(Path(value)) for key, value in optimizer["outputs"].items()}
    for path in outputs.values():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(outputs["curve_csv"], index=False)
    summary.to_csv(outputs["summary_csv"], index=False)
    plan.to_csv(outputs["operational_plan"], index=False)
    _write_markdown(Path(outputs["markdown"]), curve, summary, conclusion, optimizer)
    _create_interception_figure(curve, optimizer, Path(outputs["figure"]))
    graph_row = summary.loc[summary["strategy"] == "GraphSAGE"].iloc[0]
    random_row = summary.loc[summary["strategy"] == "Random Expected"].iloc[0]
    fifo_row = summary.loc[summary["strategy"] == "FIFO"].iloc[0]
    lgbm_row = summary.loc[summary["strategy"] == "LightGBM"].iloc[0]
    payload = {
        "project": config["project"]["name"],
        "task": "inspection_budget_optimization",
        "protocol": "fixed_test_scores_posthoc_budget_evaluation",
        "evaluation_split": optimizer["evaluation_split"],
        "seed": int(config["project"]["seed"]),
        "test_batch_count": int(len(evaluation_table)),
        "test_counterfeit_count": int(evaluation_table["y_true"].sum()),
        "budget_range_percent": {
            "start": int(optimizer["budget_percentages"]["start"]),
            "stop": int(optimizer["budget_percentages"]["stop"]),
            "step": int(optimizer["budget_percentages"]["step"]),
        },
        "strategies": {
            str(row["strategy"]): _summary_row(row)
            for _, row in summary.iterrows()
        },
        "best_strategy": best_strategy,
        "graphsage_improvement": {
            "normalized_auc_over_random": float(graph_row["normalized_interception_auc"] - random_row["normalized_interception_auc"]),
            "normalized_auc_over_fifo": float(graph_row["normalized_interception_auc"] - fifo_row["normalized_interception_auc"]),
            "normalized_auc_over_lightgbm": float(graph_row["normalized_interception_auc"] - lgbm_row["normalized_interception_auc"]),
            "interception_at_5_percent_minus_random": float(graph_row["interception_at_5_percent"] - random_row["interception_at_5_percent"]),
            "interception_at_5_percent_minus_fifo": float(graph_row["interception_at_5_percent"] - fifo_row["interception_at_5_percent"]),
            "interception_at_10_percent_minus_lightgbm": float(graph_row["interception_at_10_percent"] - lgbm_row["interception_at_10_percent"]),
        },
        "quality_checks": {
            "models_retrained": False,
            "thresholds_changed": False,
            "test_only_evaluation": True,
            "labels_used_only_for_evaluation": True,
            "attack_manifest_read": False,
            "operational_plan_contains_ground_truth": False,
        },
        "limitations": LIMITATIONS,
    }
    Path(outputs["json"]).write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return {
        "payload": payload,
        "budget_schedule": schedule,
        "curve": curve,
        "summary": summary,
        "operational_plan": plan,
        "outputs": outputs,
        "conclusion": conclusion,
    }


def determine_best_strategy(summary_df: pd.DataFrame) -> str:
    """Select best descriptive strategy by AUC and key early budgets."""
    order = {name: i for i, name in enumerate(STRATEGY_ORDER)}
    ranked = summary_df.copy()
    ranked["_order"] = ranked["strategy"].map(order)
    best = ranked.sort_values(
        [
            "normalized_interception_auc",
            "interception_at_5_percent",
            "interception_at_10_percent",
            "_order",
        ],
        ascending=[False, False, False, True],
    ).iloc[0]
    return str(best["strategy"])


def main() -> None:
    """CLI for Day 12 inspection-budget optimization."""
    config = load_config()
    result = run_inspection_optimization(config)
    payload = result["payload"]
    summary = result["summary"]
    curve = result["curve"]
    print("Inspection optimization complete.")
    print(f"Test batch count: {payload['test_batch_count']}")
    print(f"Counterfeit test count: {payload['test_counterfeit_count']}")
    print(f"Budget range: {payload['budget_range_percent']}")
    print("Strategy summary:")
    print(_summary_for_display(summary).to_string(index=False))
    key = curve.loc[curve["budget_percentage"].isin(config["optimizer"]["key_budget_percentages"])]
    print("Interception at key budgets:")
    print(key.pivot(index="budget_percentage", columns="strategy", values="interception_rate").to_string())
    print(f"Best strategy: {payload['best_strategy']}")
    print(f"GraphSAGE improvement: {payload['graphsage_improvement']}")
    print(f"Operational inspection-plan rows: {len(result['operational_plan'])}")
    print(f"Output paths: {result['outputs']}")
    print("Models retrained: False")
    print("Thresholds changed: False")
    print("Labels used only for evaluation: True")
    print("attack_manifest.csv read: False")
    print("Operational ground-truth leakage: False")


def _rank_by_score(test_df: pd.DataFrame, score_column: str, strategy_name: str) -> pd.DataFrame:
    ranked = _remove_ground_truth_columns(test_df)
    ranked["score"] = ranked[score_column].astype(float)
    ranked = ranked.sort_values(["score", "batch_id"], ascending=[False, True]).reset_index(drop=True)
    ranked["inspection_rank"] = np.arange(1, len(ranked) + 1)
    ranked["strategy"] = strategy_name
    return ranked


def _remove_ground_truth_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    return dataframe.drop(columns=[column for column in GROUND_TRUTH_FORBIDDEN if column in dataframe.columns])


def _attach_evaluation_labels(ranked_df: pd.DataFrame, evaluation_df: pd.DataFrame) -> pd.DataFrame:
    labels = evaluation_df[["batch_id", "y_true"]].copy()
    return ranked_df.merge(labels, on="batch_id", how="left", validate="one_to_one")


def _calculate_interception_auc(ordered_curve: pd.DataFrame) -> tuple[float, float]:
    if len(ordered_curve) < 2:
        raise ValueError("At least two budget points are required to calculate interception AUC.")
    ordered = ordered_curve.sort_values("budget_percentage")
    x = ordered["budget_percentage"].to_numpy(dtype=float) / 100.0
    y = ordered["interception_rate"].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Budget percentages and interception rates must be finite for AUC.")
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("Budget percentages must be strictly increasing for AUC.")
    width = float(x.max() - x.min())
    if width == 0.0:
        raise ValueError("AUC x-range width must be positive.")
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    partial_auc = float(trapezoid(y, x))
    normalized_auc = partial_auc / width
    if normalized_auc < -AUC_TOLERANCE or normalized_auc > 1.0 + AUC_TOLERANCE:
        raise ValueError("Normalized interception AUC must be between 0 and 1.")
    normalized_auc = min(1.0, max(0.0, normalized_auc))
    return partial_auc, float(normalized_auc)


def _value_at_percentage(curve: pd.DataFrame, percentage: int, column: str) -> float:
    exact = curve.loc[curve["budget_percentage"] == int(percentage), column]
    if not exact.empty:
        return float(exact.iloc[0])
    before = curve.loc[curve["budget_percentage"] <= int(percentage), column]
    return float(before.iloc[-1]) if not before.empty else 0.0


def _summary_row(row: pd.Series) -> dict[str, Any]:
    return {column: _jsonable(row[column]) for column in row.index if column != "strategy"}


def optional_number(value: Any) -> float | None:
    """Return a finite float or None for optional numeric report fields."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def format_optional_budget(value: Any) -> str:
    """Format an optional budget percentage for human-readable reports."""
    numeric = optional_number(value)
    if numeric is None:
        return "Not reached"
    return f"{numeric:.0f}%"


def _summary_for_display(summary: pd.DataFrame) -> pd.DataFrame:
    display = summary.copy()
    for column in display.columns:
        if column.startswith("budget_to_"):
            display[column] = display[column].map(format_optional_budget)
    return display


def _write_markdown(
    output_path: Path,
    curve: pd.DataFrame,
    summary: pd.DataFrame,
    conclusion: str,
    optimizer_config: dict[str, Any],
) -> Path:
    key_budgets = list(optimizer_config["key_budget_percentages"])
    key = curve.loc[curve["budget_percentage"].isin(key_budgets)]
    pivot = key.pivot(index=["budget_percentage", "budget_count"], columns="strategy", values="interception_rate").reset_index()
    precision = key.loc[key["strategy"] == "GraphSAGE", ["budget_percentage", "precision_at_k"]]
    pivot = pivot.merge(precision, on="budget_percentage", how="left")
    pivot = pivot.rename(
        columns={
            "budget_percentage": "Budget",
            "budget_count": "Inspections",
            "GraphSAGE": "GraphSAGE Interception",
            "LightGBM": "LightGBM Interception",
            "FIFO": "FIFO Interception",
            "Random Expected": "Random Expected",
            "precision_at_k": "GraphSAGE Precision@k",
        }
    )
    lines = [
        "# PharmaGraph-Integrity Inspection Optimization",
        "",
        "## Protocol",
        "",
        "- Fixed test split.",
        "- Frozen GraphSAGE and LightGBM scores.",
        "- No model retraining.",
        "- Budgets from 1% to 30%.",
        "- Equal unit inspection cost.",
        "- Labels used only for post-hoc interception measurement.",
        "",
        "## Strategy Definitions",
        "",
        "- GraphSAGE top-k: rank by frozen GraphSAGE probability.",
        "- LightGBM top-k: rank by frozen LightGBM probability.",
        "- FIFO: rank by earliest batch event timestamp.",
        "- Expected random: analytical uniform random expectation.",
        "",
        "## Key Budget Results",
        "",
        _markdown_table(pivot),
        "",
        "## Curve Summary",
        "",
        _markdown_table(_summary_for_display(summary)),
        "",
        "## Main Finding",
        "",
        conclusion,
        "",
        "## Limitations",
        "",
    ]
    lines.extend(f"- {limitation}." for limitation in LIMITATIONS)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _create_interception_figure(
    curve: pd.DataFrame,
    optimizer_config: dict[str, Any],
    output_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    for strategy in STRATEGY_ORDER:
        group = curve.loc[curve["strategy"] == strategy].sort_values("budget_percentage")
        ax.plot(
            group["budget_percentage"],
            group["interception_rate"] * 100.0,
            marker="o",
            markevery=[
                i
                for i, percentage in enumerate(group["budget_percentage"])
                if int(percentage) in set(optimizer_config["key_budget_percentages"])
            ],
            label=strategy,
        )
    ax.set_ylim(0, 100)
    ax.set_xlim(
        int(optimizer_config["budget_percentages"]["start"]),
        int(optimizer_config["budget_percentages"]["stop"]),
    )
    ax.set_xlabel("Inspection budget (% of test batches)")
    ax.set_ylabel("Counterfeit batches intercepted (%)")
    ax.set_title("Inspection-Budget Interception Curve")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def _markdown_table(dataframe: pd.DataFrame) -> str:
    if dataframe.empty:
        return "_No rows._"
    columns = list(dataframe.columns)
    rows = [
        "| " + " | ".join(str(column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in dataframe.iterrows():
        rows.append("| " + " | ".join(_format_value(row[column]) for column in columns) + " |")
    return "\n".join(rows)


def _format_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return "Not reached"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def _validate_probability(dataframe: pd.DataFrame, column: str) -> None:
    if column not in dataframe.columns:
        raise ValueError(f"Missing required probability column: {column}")
    values = pd.to_numeric(dataframe[column], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{column} must be finite.")
    if not values.between(0.0, 1.0).all():
        raise ValueError(f"{column} must be between 0 and 1.")


def _require_columns(dataframe: pd.DataFrame, name: str, columns: Iterable[str]) -> None:
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return optional_number(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


if __name__ == "__main__":
    main()
