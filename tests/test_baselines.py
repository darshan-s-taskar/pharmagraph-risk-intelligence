"""Tests for Day 8 batch-authenticity baselines."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.models import baselines
from src.models.baselines import (
    assess_difficulty_gate,
    compute_binary_metrics,
    load_baseline_dataset,
    run_baselines,
    select_probability_threshold,
    train_lightgbm_baseline,
    train_majority_baseline,
    train_random_forest_baseline,
    train_rules_baseline,
    validate_baseline_dataset,
)


class DummyBooster:
    """Small LightGBM booster stand-in for output tests."""

    def __init__(self, feature_count: int) -> None:
        self.feature_count = feature_count

    def feature_importance(self, importance_type: str) -> np.ndarray:
        if importance_type == "gain":
            return np.arange(self.feature_count, 0, -1, dtype=float)
        return np.ones(self.feature_count, dtype=int)


class DummyModel:
    """Picklable classifier stand-in with deterministic probabilities."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DummyModel":
        self.booster_ = DummyBooster(X.shape[1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        scores = X["total_violation_count"].astype(float).to_numpy()
        probabilities = np.clip(scores / max(float(scores.max()), 1.0), 0.0, 1.0)
        return np.column_stack([1.0 - probabilities, probabilities])


def _tiny_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    batch_ids = [f"B{index:06d}" for index in range(1, 13)]
    features = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "total_violation_count": [0, 2, 1, 3, 0, 2, 1, 4, 0, 3, 1, 2],
            "quantity": [100, 300, 150, 450, 120, 320, 180, 500, 130, 420, 160, 330],
            "mean_temperature_c": [22.0, 20.0, 21.0, 19.0, 23.0, 20.5, 21.5, 18.5, 22.5, 19.5, 21.2, 20.3],
        }
    )
    labels = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "batch_authenticity": [
                "genuine",
                "counterfeit",
                "genuine",
                "counterfeit",
                "genuine",
                "counterfeit",
                "genuine",
                "counterfeit",
                "genuine",
                "counterfeit",
                "genuine",
                "counterfeit",
            ],
            "true_source_node_id": ["", "D001", "", "W001", "", "D002", "", "W002", "", "D003", "", "W003"],
            "attack_types": ["", "source_injection", "", "route_deviation", "", "custody_break", "", "collusion", "", "duplicate_scan", "", "source_injection"],
            "inspection_priority": [0, 1, 0, 2, 0, 2, 0, 3, 0, 2, 0, 1],
        }
    )
    splits = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "split": [
                "train",
                "train",
                "train",
                "train",
                "val",
                "val",
                "val",
                "val",
                "test",
                "test",
                "test",
                "test",
            ],
        }
    )
    return features, labels, splits


def _temp_config(tmp_path: Path) -> dict[str, Any]:
    config = copy.deepcopy(load_config())
    config["project"]["seed"] = 11
    config["paths"]["data_dir"] = str(tmp_path / "data")
    config["paths"]["results_dir"] = str(tmp_path / "results")
    config["graph"]["batch_features_path"] = str(tmp_path / "data" / "batch_features.csv")
    config["graph"]["splits_path"] = str(tmp_path / "data" / "batch_splits.csv")
    return config


def _write_tiny_dataset(tmp_path: Path) -> dict[str, Any]:
    features, labels, splits = _tiny_frames()
    config = _temp_config(tmp_path)
    data_dir = Path(config["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    features.to_csv(config["graph"]["batch_features_path"], index=False)
    labels.to_csv(data_dir / "labels_batches.csv", index=False)
    splits.to_csv(config["graph"]["splits_path"], index=False)
    return config


def test_load_baseline_dataset_preserves_rows_and_maps_target(tmp_path: Path) -> None:
    config = _write_tiny_dataset(tmp_path)

    X, y, split, batch_ids = load_baseline_dataset(config)

    assert len(X) == 12
    assert len(batch_ids.unique()) == 12
    assert set(y) == {0, 1}
    assert y.iloc[0] == 0
    assert y.iloc[1] == 1
    assert "batch_id" not in X.columns
    assert "batch_authenticity" not in X.columns
    assert set(split) == {"train", "val", "test"}


def test_dataset_validation_rejects_duplicate_ids_unknown_splits_and_bad_classes() -> None:
    features, labels, splits = _tiny_frames()
    duplicate_features = pd.concat([features, features.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate batch_id"):
        validate_baseline_dataset(duplicate_features, labels, splits)

    bad_splits = splits.copy()
    bad_splits.loc[0, "split"] = "holdout"
    with pytest.raises(ValueError, match="Unknown split"):
        validate_baseline_dataset(features, labels, bad_splits)

    one_class = labels.copy()
    one_class.loc[one_class["batch_id"].isin(["B000001", "B000002", "B000003", "B000004"]), "batch_authenticity"] = "genuine"
    with pytest.raises(ValueError, match="both classes"):
        validate_baseline_dataset(features, one_class, splits)


@pytest.mark.parametrize("bad_column", ["batch_authenticity", "true_source_node_id", "attack_types"])
def test_dataset_validation_rejects_label_leakage_columns(bad_column: str) -> None:
    features, labels, splits = _tiny_frames()
    features[bad_column] = 1

    with pytest.raises(ValueError, match="leaks"):
        validate_baseline_dataset(features, labels, splits)


def test_dataset_validation_rejects_non_numeric_nan_and_infinity() -> None:
    features, labels, splits = _tiny_frames()
    non_numeric = features.copy()
    non_numeric["quantity"] = "high"
    with pytest.raises(ValueError, match="numeric"):
        validate_baseline_dataset(non_numeric, labels, splits)

    with_nan = features.copy()
    with_nan.loc[0, "quantity"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        validate_baseline_dataset(with_nan, labels, splits)

    with_inf = features.copy()
    with_inf["quantity"] = with_inf["quantity"].astype(float)
    with_inf.loc[0, "quantity"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        validate_baseline_dataset(with_inf, labels, splits)


def test_compute_binary_metrics_known_example() -> None:
    metrics = compute_binary_metrics(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [0.1, 0.8, 0.4, 0.9],
    )

    assert set(metrics) == set(baselines.METRIC_COLUMNS)
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["true_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_positives"] == 1
    assert metrics["predicted_positive_count"] == 2


def test_threshold_selection_uses_supplied_validation_arrays() -> None:
    y_true = [0, 1, 1, 0]
    probabilities = [0.1, 0.35, 0.8, 0.7]

    threshold, metrics = select_probability_threshold(y_true, probabilities, [0.5])

    assert threshold == 0.5
    assert metrics["true_positives"] == 1


def test_rules_baseline_uses_only_total_violation_count_and_is_deterministic() -> None:
    features, labels, _ = _tiny_frames()
    y = labels["batch_authenticity"].map({"genuine": 0, "counterfeit": 1})
    X_val = features.drop(columns=["batch_id"]).copy()
    noisy = X_val.copy()
    noisy["quantity"] = list(reversed(noisy["quantity"].tolist()))

    first = train_rules_baseline(X_val, y, X_val, y, [0, 1, 2, 3])
    second = train_rules_baseline(X_val, y, noisy, y, [0, 1, 2, 3])

    assert first["selected_threshold"] == second["selected_threshold"]
    assert first["selected_hyperparameters"]["feature"] == "total_violation_count"


def test_random_forest_and_lightgbm_train_and_predict_probabilities() -> None:
    config = copy.deepcopy(load_config())
    config["project"]["seed"] = 5
    features, labels, splits = _tiny_frames()
    X = features.drop(columns=["batch_id"])
    y = labels["batch_authenticity"].map({"genuine": 0, "counterfeit": 1})
    train_mask = splits["split"] == "train"
    val_mask = splits["split"] == "val"
    thresholds = [0.3, 0.5]
    rf_params = [{"n_estimators": 20, "max_depth": 3, "min_samples_leaf": 1, "max_features": "sqrt"}]
    lgbm_params = [{"n_estimators": 10, "learning_rate": 0.1, "num_leaves": 3, "min_child_samples": 1}]

    rf = train_random_forest_baseline(
        X.loc[train_mask],
        y.loc[train_mask],
        X.loc[val_mask],
        y.loc[val_mask],
        config,
        param_grid=rf_params,
        threshold_candidates=thresholds,
    )
    lgbm = train_lightgbm_baseline(
        X.loc[train_mask],
        y.loc[train_mask],
        X.loc[val_mask],
        y.loc[val_mask],
        config,
        param_grid=lgbm_params,
        threshold_candidates=thresholds,
    )

    for result in [rf, lgbm]:
        probabilities = result["model"].predict_proba(X)[:, 1]
        predictions = (probabilities >= result["selected_threshold"]).astype(int)
        assert ((probabilities >= 0) & (probabilities <= 1)).all()
        assert set(predictions).issubset({0, 1})


def test_same_seed_produces_identical_selected_parameters() -> None:
    config = copy.deepcopy(load_config())
    config["project"]["seed"] = 17
    features, labels, splits = _tiny_frames()
    X = features.drop(columns=["batch_id"])
    y = labels["batch_authenticity"].map({"genuine": 0, "counterfeit": 1})
    train_mask = splits["split"] == "train"
    val_mask = splits["split"] == "val"
    params = [{"n_estimators": 20, "max_depth": 3, "min_samples_leaf": 1, "max_features": "sqrt"}]

    first = train_random_forest_baseline(
        X.loc[train_mask],
        y.loc[train_mask],
        X.loc[val_mask],
        y.loc[val_mask],
        config,
        param_grid=params,
        threshold_candidates=[0.5],
    )
    second = train_random_forest_baseline(
        X.loc[train_mask],
        y.loc[train_mask],
        X.loc[val_mask],
        y.loc[val_mask],
        config,
        param_grid=params,
        threshold_candidates=[0.5],
    )

    assert first["selected_hyperparameters"] == second["selected_hyperparameters"]
    np.testing.assert_allclose(
        first["model"].predict_proba(X)[:, 1],
        second["model"].predict_proba(X)[:, 1],
    )


def test_majority_baseline_has_zero_positive_recall_and_f1() -> None:
    y_val = pd.Series([0, 1, 0, 1])
    result = train_majority_baseline(y_val, y_val)

    assert result["validation_metrics"]["recall"] == 0
    assert result["validation_metrics"]["f1"] == 0


@pytest.mark.parametrize(
    ("value", "status"),
    [
        (0.1, "too_hard"),
        (0.6, "review_low"),
        (0.8, "pass"),
        (0.95, "review_high"),
        (0.99, "too_easy"),
    ],
)
def test_assess_difficulty_gate_statuses(value: float, status: str) -> None:
    assert assess_difficulty_gate(value)["status"] == status


def test_run_baselines_writes_required_outputs_without_manifest_or_ground_truth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _write_tiny_dataset(tmp_path)

    def fake_rf(*args: object, **kwargs: object) -> dict[str, Any]:
        model = DummyModel().fit(args[0], args[1])
        probabilities = model.predict_proba(args[2])[:, 1]
        threshold, metrics = select_probability_threshold(args[3], probabilities, [0.5])
        return {
            "model": model,
            "selected_threshold": threshold,
            "selected_hyperparameters": {"fake": "rf"},
            "validation_metrics": metrics,
            "fit_time_seconds": 0.0,
        }

    def fake_lgbm(*args: object, **kwargs: object) -> dict[str, Any]:
        model = DummyModel().fit(args[0], args[1])
        probabilities = model.predict_proba(args[2])[:, 1]
        threshold, metrics = select_probability_threshold(args[3], probabilities, [0.5])
        return {
            "model": model,
            "selected_threshold": threshold,
            "selected_hyperparameters": {"fake": "lgbm"},
            "validation_metrics": metrics,
            "fit_time_seconds": 0.0,
        }

    monkeypatch.setattr(baselines, "train_random_forest_baseline", fake_rf)
    monkeypatch.setattr(baselines, "train_lightgbm_baseline", fake_lgbm)

    result = run_baselines(config)
    results_dir = Path(config["paths"]["results_dir"])
    with (results_dir / "baselines.json").open("r", encoding="utf-8") as file:
        payload = json.load(file)
    predictions = pd.read_csv(results_dir / "baseline_predictions.csv")

    assert {"project", "task", "models", "difficulty_gate"}.issubset(payload)
    assert set(payload["models"]) == {"majority", "rules_only", "random_forest", "lightgbm"}
    assert len(predictions) == 12
    assert predictions["batch_id"].is_unique
    assert {
        "true_source_node_id",
        "attack_types",
        "inspection_priority",
    }.isdisjoint(predictions.columns)
    assert result["attack_manifest_read"] is False
