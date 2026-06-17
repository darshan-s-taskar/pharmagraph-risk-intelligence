"""Batch-authenticity baseline models and difficulty gate."""

from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterSampler


BANNED_FEATURE_NAMES = {
    "batch_authenticity",
    "true_source_node_id",
    "attack_types",
    "inspection_priority",
}

BANNED_FEATURE_SUBSTRINGS = {
    "label",
    "target",
    "authenticity",
    "true_source",
    "inspection_priority",
    "attack_type",
    "risk_category",
    "compromised",
    "counterfeit",
    "is_counterfeit",
    "fraud",
    "source_node",
}

METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "balanced_accuracy",
    "true_negatives",
    "false_positives",
    "false_negatives",
    "true_positives",
    "predicted_positive_count",
]


def load_baseline_dataset(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load validated baseline features, target, splits, and batch IDs."""
    graph_config = config["graph"]
    features_df = pd.read_csv(graph_config["batch_features_path"])
    labels_df = pd.read_csv(Path(config["paths"]["data_dir"]) / "labels_batches.csv")
    splits_df = pd.read_csv(graph_config["splits_path"])
    validate_baseline_dataset(features_df, labels_df, splits_df)

    merged = (
        features_df.merge(labels_df[["batch_id", "batch_authenticity"]], on="batch_id", validate="one_to_one")
        .merge(splits_df, on="batch_id", validate="one_to_one")
        .sort_values("batch_id")
        .reset_index(drop=True)
    )
    y = merged["batch_authenticity"].map({"genuine": 0, "counterfeit": 1}).astype(int)
    split = merged["split"].astype(str)
    batch_ids = merged["batch_id"].astype(str)
    X = merged.drop(columns=["batch_id", "batch_authenticity", "split"])
    validate_no_feature_leakage(X.columns)
    return X, y, split, batch_ids


def validate_baseline_dataset(
    features_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    splits_df: pd.DataFrame,
) -> None:
    """Validate one-to-one baseline data joins and no feature leakage."""
    for name, dataframe in [
        ("batch_features", features_df),
        ("labels_batches", labels_df),
        ("batch_splits", splits_df),
    ]:
        if "batch_id" not in dataframe.columns:
            raise ValueError(f"{name} must contain batch_id.")
        if dataframe["batch_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate batch_id values.")

    feature_ids = set(features_df["batch_id"])
    label_ids = set(labels_df["batch_id"])
    split_ids = set(splits_df["batch_id"])
    if feature_ids != label_ids or feature_ids != split_ids:
        raise ValueError("Feature, label, and split files must contain identical batches.")

    unknown_splits = set(splits_df["split"]) - {"train", "val", "test"}
    if unknown_splits:
        raise ValueError(f"Unknown split values: {sorted(unknown_splits)}")
    if not splits_df["batch_id"].is_unique:
        raise ValueError("Train, validation, and test IDs must be disjoint.")

    labels = labels_df.set_index("batch_id")["batch_authenticity"]
    for split_name, group in splits_df.groupby("split"):
        classes = set(labels.loc[group["batch_id"]])
        if classes != {"genuine", "counterfeit"}:
            raise ValueError(f"Split {split_name} must contain both classes.")

    feature_columns = [column for column in features_df.columns if column != "batch_id"]
    validate_no_feature_leakage(feature_columns)
    if not feature_columns:
        raise ValueError("At least one feature column is required.")

    for column in feature_columns:
        if not pd.api.types.is_numeric_dtype(features_df[column]):
            raise ValueError(f"Feature column must be numeric: {column}")
    values = features_df[feature_columns].to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError("Feature matrix contains missing values.")
    if not np.isfinite(values).all():
        raise ValueError("Feature matrix contains non-finite values.")


def validate_no_feature_leakage(feature_names: Iterable[str]) -> None:
    """Raise when baseline feature names include target or attack fields."""
    for feature_name in feature_names:
        normalized = str(feature_name).strip().lower()
        if normalized in BANNED_FEATURE_NAMES:
            raise ValueError(f"Feature leaks target or attack field: {feature_name}")
        for substring in BANNED_FEATURE_SUBSTRINGS:
            if substring in normalized:
                raise ValueError(f"Feature leaks target or attack field: {feature_name}")


def compute_binary_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_probability: Iterable[float],
) -> dict[str, Any]:
    """Compute binary classification metrics for counterfeit class 1."""
    y_true_array = np.asarray(list(y_true), dtype=int)
    y_pred_array = np.asarray(list(y_pred), dtype=int)
    y_probability_array = np.asarray(list(y_probability), dtype=float)
    tn, fp, fn, tp = confusion_matrix(
        y_true_array,
        y_pred_array,
        labels=[0, 1],
    ).ravel()
    return {
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "precision": float(
            precision_score(y_true_array, y_pred_array, zero_division=0)
        ),
        "recall": float(recall_score(y_true_array, y_pred_array, zero_division=0)),
        "f1": float(f1_score(y_true_array, y_pred_array, zero_division=0)),
        "roc_auc": _safe_auc(roc_auc_score, y_true_array, y_probability_array),
        "pr_auc": _safe_auc(average_precision_score, y_true_array, y_probability_array),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true_array, y_pred_array)
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "predicted_positive_count": int(y_pred_array.sum()),
    }


def select_probability_threshold(
    y_true: Iterable[int],
    probabilities: Iterable[float],
    candidate_thresholds: Iterable[float],
) -> tuple[float, dict[str, Any]]:
    """Select a threshold using validation F1 with recall tie-break."""
    y_true_array = np.asarray(list(y_true), dtype=int)
    probabilities_array = np.asarray(list(probabilities), dtype=float)
    best_threshold: float | None = None
    best_metrics: dict[str, Any] | None = None
    for threshold in candidate_thresholds:
        threshold = float(threshold)
        predictions = (probabilities_array >= threshold).astype(int)
        metrics = compute_binary_metrics(y_true_array, predictions, probabilities_array)
        if _is_better_threshold(
            metrics,
            threshold,
            best_metrics,
            best_threshold,
        ):
            best_threshold = threshold
            best_metrics = metrics
    if best_threshold is None or best_metrics is None:
        raise ValueError("No candidate thresholds supplied.")
    return best_threshold, best_metrics


def train_majority_baseline(
    y_val: pd.Series,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate the always-genuine majority baseline."""
    val_probability = np.zeros(len(y_val), dtype=float)
    test_probability = np.zeros(len(y_test), dtype=float)
    return {
        "model": None,
        "selected_threshold": None,
        "selected_hyperparameters": {},
        "validation_metrics": compute_binary_metrics(
            y_val,
            np.zeros(len(y_val), dtype=int),
            val_probability,
        ),
        "test_metrics": compute_binary_metrics(
            y_test,
            np.zeros(len(y_test), dtype=int),
            test_probability,
        ),
        "val_probability": val_probability,
        "test_probability": test_probability,
        "fit_time_seconds": 0.0,
    }


def train_rules_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    thresholds: Iterable[int],
) -> dict[str, Any]:
    """Select a rules-only threshold using total_violation_count."""
    del X_train, y_train
    if "total_violation_count" not in X_val.columns:
        raise ValueError("Rules-only baseline requires total_violation_count.")
    scores = X_val["total_violation_count"].astype(float).to_numpy()
    max_score = max(float(scores.max()), 1.0)
    probabilities = np.clip(scores / max_score, 0.0, 1.0)
    best_threshold: int | None = None
    best_metrics: dict[str, Any] | None = None
    for threshold in thresholds:
        threshold = int(threshold)
        predictions = (scores >= threshold).astype(int)
        metrics = compute_binary_metrics(y_val, predictions, probabilities)
        if _is_better_rules_threshold(metrics, threshold, best_metrics, best_threshold):
            best_threshold = threshold
            best_metrics = metrics
    if best_threshold is None or best_metrics is None:
        raise ValueError("No rules thresholds supplied.")
    return {
        "model": None,
        "selected_threshold": best_threshold,
        "selected_hyperparameters": {"feature": "total_violation_count"},
        "validation_metrics": best_metrics,
        "fit_time_seconds": 0.0,
    }


def train_random_forest_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: dict[str, Any],
    param_grid: list[dict[str, Any]] | None = None,
    threshold_candidates: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Select and fit a Random Forest baseline using validation F1."""
    start = time.perf_counter()
    seed = int(config["project"]["seed"])
    if param_grid is None:
        param_grid = [
            {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
                "max_features": "sqrt",
            }
            for n_estimators, max_depth, min_samples_leaf in itertools.product(
                [200, 400],
                [8, 16, None],
                [1, 3, 5],
            )
        ]
    threshold_candidates = list(
        threshold_candidates or config["models"]["baseline"]["threshold_candidates"]
    )
    best: dict[str, Any] | None = None
    for params in param_grid:
        model = RandomForestClassifier(
            **params,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        val_prob = _positive_probability(model, X_val)
        threshold, metrics = select_probability_threshold(
            y_val,
            val_prob,
            threshold_candidates,
        )
        candidate = {
            "model": model,
            "selected_threshold": threshold,
            "selected_hyperparameters": params,
            "validation_metrics": metrics,
        }
        if best is None or _is_better_model(candidate, best, model_family="rf"):
            best = candidate
    if best is None:
        raise ValueError("No Random Forest configurations evaluated.")
    best["fit_time_seconds"] = float(time.perf_counter() - start)
    return best


def train_lightgbm_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: dict[str, Any],
    param_grid: list[dict[str, Any]] | None = None,
    threshold_candidates: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Select and fit a LightGBM baseline using validation F1."""
    start = time.perf_counter()
    seed = int(config["project"]["seed"])
    if param_grid is None:
        sampled = ParameterSampler(
            {
                "n_estimators": [100, 200, 300],
                "learning_rate": [0.03, 0.05, 0.10],
                "num_leaves": [7, 15, 31],
                "min_child_samples": [10, 20, 40],
            },
            n_iter=25,
            random_state=seed,
        )
        param_grid = list(sampled)
    threshold_candidates = list(
        threshold_candidates or config["models"]["baseline"]["threshold_candidates"]
    )
    best: dict[str, Any] | None = None
    for params in param_grid:
        model = LGBMClassifier(
            **params,
            objective="binary",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(X_train, y_train)
        val_prob = _positive_probability(model, X_val)
        threshold, metrics = select_probability_threshold(
            y_val,
            val_prob,
            threshold_candidates,
        )
        candidate = {
            "model": model,
            "selected_threshold": threshold,
            "selected_hyperparameters": params,
            "validation_metrics": metrics,
        }
        if best is None or _is_better_model(candidate, best, model_family="lgbm"):
            best = candidate
    if best is None:
        raise ValueError("No LightGBM configurations evaluated.")
    best["fit_time_seconds"] = float(time.perf_counter() - start)
    return best


def assess_difficulty_gate(test_f1: float) -> dict[str, Any]:
    """Classify dataset difficulty using LightGBM test F1."""
    if test_f1 > 0.97:
        status = "too_easy"
        message = (
            "DIFFICULTY GATE FAILED: dataset is too easy. Inspect feature importance "
            "and revise the Day 5 generator before training the GNN."
        )
    elif test_f1 > 0.90:
        status = "review_high"
        message = "Difficulty gate warning: baseline F1 is high; inspect feature importance."
    elif test_f1 >= 0.70:
        status = "pass"
        message = "Difficulty gate passed."
    elif test_f1 >= 0.55:
        status = "review_low"
        message = "Difficulty gate warning: baseline F1 is below the target band."
    else:
        status = "too_hard"
        message = (
            "DIFFICULTY GATE FAILED: dataset may be too noisy or weakly connected "
            "to observable features."
        )
    return {
        "primary_model": "lightgbm",
        "primary_metric": "f1",
        "value": float(test_f1),
        "status": status,
        "message": message,
    }


def run_baselines(config: dict[str, Any]) -> dict[str, Any]:
    """Train, evaluate, and save all Day 8 baselines."""
    X, y, split, batch_ids = load_baseline_dataset(config)
    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"
    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_val, y_val = X.loc[val_mask], y.loc[val_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]

    majority = train_majority_baseline(y_val, y_test)
    rules = train_rules_baseline(
        X_train,
        y_train,
        X_val,
        y_val,
        config["models"]["baseline"]["rules_threshold_candidates"],
    )
    rf = train_random_forest_baseline(X_train, y_train, X_val, y_val, config)
    lgbm = train_lightgbm_baseline(X_train, y_train, X_val, y_val, config)

    models = {
        "majority": majority,
        "rules_only": rules,
        "random_forest": rf,
        "lightgbm": lgbm,
    }
    predictions = _build_predictions(
        X,
        y,
        split,
        batch_ids,
        models,
    )
    _evaluate_models_on_test(models, X_test, y_test)
    difficulty_gate = assess_difficulty_gate(models["lightgbm"]["test_metrics"]["f1"])
    output = _result_payload(config, X, y, split, models, difficulty_gate)
    feature_importance = _lightgbm_feature_importance(lgbm["model"], X.columns)
    audit = _feature_importance_audit(feature_importance)
    output["feature_importance_audit"] = audit

    _save_outputs(config, output, predictions, feature_importance, models)
    return output


def _build_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    split: pd.Series,
    batch_ids: pd.Series,
    models: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    majority_probability = np.zeros(len(X), dtype=float)
    rules_score = X["total_violation_count"].astype(float).to_numpy()
    rules_prediction = (rules_score >= models["rules_only"]["selected_threshold"]).astype(int)
    rf_probability = _positive_probability(models["random_forest"]["model"], X)
    rf_prediction = (
        rf_probability >= models["random_forest"]["selected_threshold"]
    ).astype(int)
    lgbm_probability = _positive_probability(models["lightgbm"]["model"], X)
    lgbm_prediction = (
        lgbm_probability >= models["lightgbm"]["selected_threshold"]
    ).astype(int)
    return pd.DataFrame(
        {
            "batch_id": batch_ids,
            "split": split,
            "y_true": y,
            "majority_probability": majority_probability,
            "majority_prediction": np.zeros(len(X), dtype=int),
            "rules_score": rules_score,
            "rules_prediction": rules_prediction,
            "random_forest_probability": rf_probability,
            "random_forest_prediction": rf_prediction,
            "lightgbm_probability": lgbm_probability,
            "lightgbm_prediction": lgbm_prediction,
        }
    )


def _evaluate_models_on_test(
    models: dict[str, dict[str, Any]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    rules_score = X_test["total_violation_count"].astype(float).to_numpy()
    rules_probability = np.clip(rules_score / max(float(rules_score.max()), 1.0), 0.0, 1.0)
    models["rules_only"]["test_metrics"] = compute_binary_metrics(
        y_test,
        (rules_score >= models["rules_only"]["selected_threshold"]).astype(int),
        rules_probability,
    )
    for model_name in ["random_forest", "lightgbm"]:
        probability = _positive_probability(models[model_name]["model"], X_test)
        prediction = (probability >= models[model_name]["selected_threshold"]).astype(int)
        models[model_name]["test_metrics"] = compute_binary_metrics(
            y_test,
            prediction,
            probability,
        )


def _result_payload(
    config: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    split: pd.Series,
    models: dict[str, dict[str, Any]],
    difficulty_gate: dict[str, Any],
) -> dict[str, Any]:
    split_counts = split.value_counts().to_dict()
    positive_counts = {
        split_name: int(y.loc[split == split_name].sum())
        for split_name in ["train", "val", "test"]
    }
    return {
        "project": config["project"]["name"],
        "task": "batch_authenticity",
        "positive_class": "counterfeit",
        "seed": int(config["project"]["seed"]),
        "feature_count": int(X.shape[1]),
        "split_counts": {key: int(split_counts.get(key, 0)) for key in ["train", "val", "test"]},
        "positive_counts": positive_counts,
        "models": {
            name: _serializable_model_result(result)
            for name, result in models.items()
        },
        "difficulty_gate": difficulty_gate,
        "leakage_check_passed": True,
        "attack_manifest_read": False,
    }


def _serializable_model_result(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "selected_threshold": _to_builtin(result.get("selected_threshold")),
        "selected_hyperparameters": _to_builtin(result.get("selected_hyperparameters", {})),
        "validation_metrics": _to_builtin(result.get("validation_metrics", {})),
        "test_metrics": _to_builtin(result.get("test_metrics", {})),
        "fit_time_seconds": float(result.get("fit_time_seconds", 0.0)),
    }


def _save_outputs(
    config: dict[str, Any],
    payload: dict[str, Any],
    predictions: pd.DataFrame,
    feature_importance: pd.DataFrame,
    models: dict[str, dict[str, Any]],
) -> None:
    results_dir = Path(config["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "baselines.json").open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
    _baselines_table(payload).to_csv(results_dir / "baselines_table.csv", index=False)
    predictions.to_csv(results_dir / "baseline_predictions.csv", index=False)
    feature_importance.to_csv(results_dir / "lightgbm_feature_importance.csv", index=False)
    joblib.dump(models["lightgbm"]["model"], results_dir / "lightgbm_baseline.joblib")
    joblib.dump(
        models["random_forest"]["model"],
        results_dir / "random_forest_baseline.joblib",
    )


def _baselines_table(payload: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for model_name, result in payload["models"].items():
        metrics = result["test_metrics"]
        row = {
            "model": model_name,
            "selected_threshold": result["selected_threshold"],
        }
        row.update({column: metrics[column] for column in METRIC_COLUMNS})
        rows.append(row)
    return pd.DataFrame(rows)


def _lightgbm_feature_importance(
    model: LGBMClassifier,
    feature_names: Iterable[str],
) -> pd.DataFrame:
    booster = model.booster_
    importance = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance_gain": booster.feature_importance(importance_type="gain"),
            "importance_split": booster.feature_importance(importance_type="split"),
        }
    )
    importance = importance.sort_values(
        ["importance_gain", "importance_split", "feature"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    importance.insert(0, "rank", range(1, len(importance) + 1))
    return importance


def _feature_importance_audit(feature_importance: pd.DataFrame) -> dict[str, Any]:
    total_gain = float(feature_importance["importance_gain"].sum())
    if total_gain <= 0:
        return {
            "top_feature_gain_fraction": 0.0,
            "top_5_gain_fraction": 0.0,
            "warnings": ["LightGBM reported zero total gain."],
        }
    top_feature_fraction = float(feature_importance.iloc[0]["importance_gain"] / total_gain)
    top_5_fraction = float(feature_importance.head(5)["importance_gain"].sum() / total_gain)
    warnings = []
    if top_feature_fraction > 0.80:
        warnings.append("One feature contributes more than 80% of total gain.")
    if top_5_fraction > 0.95:
        warnings.append("Top five features contribute more than 95% of total gain.")
    return {
        "top_feature_gain_fraction": top_feature_fraction,
        "top_5_gain_fraction": top_5_fraction,
        "warnings": warnings,
    }


def _positive_probability(model: Any, X: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(X)
    return np.asarray(probabilities[:, 1], dtype=float)


def _safe_auc(metric_fn: Any, y_true: np.ndarray, probabilities: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    return float(metric_fn(y_true, probabilities))


def _is_better_threshold(
    metrics: dict[str, Any],
    threshold: float,
    best_metrics: dict[str, Any] | None,
    best_threshold: float | None,
) -> bool:
    if best_metrics is None:
        return True
    key = (metrics["f1"], metrics["recall"], -threshold)
    best_key = (best_metrics["f1"], best_metrics["recall"], -(best_threshold or 0.0))
    return key > best_key


def _is_better_rules_threshold(
    metrics: dict[str, Any],
    threshold: int,
    best_metrics: dict[str, Any] | None,
    best_threshold: int | None,
) -> bool:
    if best_metrics is None:
        return True
    key = (metrics["f1"], metrics["recall"], -threshold)
    best_key = (best_metrics["f1"], best_metrics["recall"], -(best_threshold or 0))
    return key > best_key


def _is_better_model(
    candidate: dict[str, Any],
    best: dict[str, Any],
    model_family: str,
) -> bool:
    candidate_metrics = candidate["validation_metrics"]
    best_metrics = best["validation_metrics"]
    if model_family == "rf":
        candidate_simple = _rf_simplicity(candidate["selected_hyperparameters"])
        best_simple = _rf_simplicity(best["selected_hyperparameters"])
    else:
        candidate_simple = _lgbm_simplicity(candidate["selected_hyperparameters"])
        best_simple = _lgbm_simplicity(best["selected_hyperparameters"])
    return (
        candidate_metrics["f1"],
        candidate_metrics["pr_auc"],
        candidate_metrics["recall"],
        candidate_simple,
    ) > (
        best_metrics["f1"],
        best_metrics["pr_auc"],
        best_metrics["recall"],
        best_simple,
    )


def _rf_simplicity(params: dict[str, Any]) -> tuple[int, int]:
    depth = params.get("max_depth")
    depth_score = -999 if depth is None else -int(depth)
    return (depth_score, int(params.get("min_samples_leaf", 1)))


def _lgbm_simplicity(params: dict[str, Any]) -> tuple[int, int, float]:
    return (
        -int(params.get("num_leaves", 31)),
        int(params.get("min_child_samples", 20)),
        -float(params.get("learning_rate", 0.1)),
    )


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _to_builtin(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_builtin(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_builtin(item) for item in value)
    if isinstance(value, np.generic):
        return value.item()
    return value
