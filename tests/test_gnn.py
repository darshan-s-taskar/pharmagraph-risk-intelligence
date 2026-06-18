"""Tests for Day 9 GraphSAGE batch classifier."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch_geometric.data import Data

from src.models.baselines import select_probability_threshold
from src.models.gnn import (
    GraphSAGEBatchClassifier,
    build_gnn_predictions,
    calculate_pos_weight,
    normalize_graph_features,
    run_graphsage,
    select_best_candidate,
    set_random_seeds,
    train_graphsage_candidate,
    validate_gnn_feature_names,
    validate_gnn_graph,
)


def _tiny_graph() -> Data:
    labels = torch.tensor([-1, -1, -1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1])
    x = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.2, 0.0, 1.0, 0.0, 0.0],
            [0.4, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.1, 0.0, 1.0, 0.0],
            [0.1, 0.1, 0.0, 1.0, 0.0],
            [0.0, 0.2, 0.0, 1.0, 0.0],
            [0.1, 0.2, 0.0, 1.0, 0.0],
            [3.0, 0.1, 0.0, 0.0, 1.0],
            [3.1, 0.2, 0.0, 0.0, 1.0],
            [0.2, 0.3, 0.0, 1.0, 0.0],
            [0.1, 0.4, 0.0, 1.0, 0.0],
            [3.2, 0.3, 0.0, 0.0, 1.0],
            [0.0, 0.5, 0.0, 1.0, 0.0],
            [3.0, 0.4, 0.0, 0.0, 1.0],
            [3.3, 0.5, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    edges: list[tuple[int, int]] = []
    for batch_index in range(3, 15):
        actor_index = batch_index % 3
        edges.extend([(actor_index, batch_index), (batch_index, actor_index)])
    for left in range(3, 14):
        edges.extend([(left, left + 1), (left + 1, left)])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    actor_mask = torch.zeros(15, dtype=torch.bool)
    actor_mask[:3] = True
    batch_mask = ~actor_mask
    train_mask = torch.zeros(15, dtype=torch.bool)
    train_mask[3:9] = True
    val_mask = torch.zeros(15, dtype=torch.bool)
    val_mask[9:12] = True
    test_mask = torch.zeros(15, dtype=torch.bool)
    test_mask[12:15] = True
    return Data(
        x=x,
        edge_index=edge_index,
        actor_mask=actor_mask,
        batch_mask=batch_mask,
        batch_y=labels,
        actor_y=torch.zeros(15, dtype=torch.long),
        edge_y=torch.zeros(edge_index.shape[1], dtype=torch.long),
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        node_feature_names=[f"feature_{index}" for index in range(x.shape[1])],
    )


def _entity_index() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "graph_index": list(range(15)),
            "entity_id": [f"A{index}" for index in range(3)]
            + [f"B{index:06d}" for index in range(1, 13)],
            "entity_type": ["actor"] * 3 + ["batch"] * 12,
        }
    )


def _splits() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "batch_id": [f"B{index:06d}" for index in range(1, 13)],
            "split": ["train"] * 6 + ["val"] * 3 + ["test"] * 3,
        }
    )


def _metadata() -> dict[str, Any]:
    return {"node_feature_names": [f"feature_{index}" for index in range(5)]}


def _training_config() -> dict[str, Any]:
    return {
        "hidden_dim": 8,
        "num_layers": 2,
        "epochs": 20,
        "learning_rate": 0.05,
        "weight_decay": 0.0,
        "dropout": 0.0,
        "patience": 5,
        "min_delta": 0.0,
        "gradient_clip_norm": 5.0,
        "use_pos_weight": True,
        "threshold_candidates": [0.2, 0.4, 0.5, 0.6, 0.8],
        "search_candidates": [
            {
                "hidden_dim": 8,
                "num_layers": 2,
                "dropout": 0.0,
                "learning_rate": 0.05,
            }
        ],
    }


def _temp_config(tmp_path: Path, data: Data) -> dict[str, Any]:
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    torch.save(data, data_dir / "graph_data.pt")
    _entity_index().to_csv(data_dir / "entity_index.csv", index=False)
    _splits().to_csv(data_dir / "batch_splits.csv", index=False)
    (data_dir / "graph_metadata.json").write_text(json.dumps(_metadata()))
    return {
        "project": {"name": "PharmaGraph-Integrity", "seed": 7},
        "paths": {"data_dir": str(data_dir), "results_dir": str(results_dir)},
        "graph": {
            "graph_path": str(data_dir / "graph_data.pt"),
            "entity_index_path": str(data_dir / "entity_index.csv"),
            "splits_path": str(data_dir / "batch_splits.csv"),
            "metadata_path": str(data_dir / "graph_metadata.json"),
        },
        "models": {"gnn": _training_config()},
    }


def test_graphsage_forward_and_encode_shapes_on_cpu() -> None:
    data = _tiny_graph()
    model = GraphSAGEBatchClassifier(5, 8, 2, 0.1)

    embeddings = model.encode(data.x, data.edge_index)
    logits = model(data.x, data.edge_index)

    assert embeddings.shape == (data.num_nodes, 8)
    assert logits.shape == (data.num_nodes,)
    assert next(model.parameters()).device.type == "cpu"


def test_loss_uses_only_train_batch_nodes_and_ignores_other_nodes() -> None:
    data = _tiny_graph()
    logits = torch.zeros(data.num_nodes, requires_grad=True)
    loss = nn.BCEWithLogitsLoss()(
        logits[data.train_mask],
        data.batch_y[data.train_mask].float(),
    )
    loss.backward()

    assert logits.grad is not None
    assert logits.grad[data.actor_mask].abs().sum().item() == 0
    assert logits.grad[data.val_mask].abs().sum().item() == 0
    assert logits.grad[data.test_mask].abs().sum().item() == 0
    assert logits.grad[data.train_mask].abs().sum().item() > 0


def test_pos_weight_is_calculated_only_from_train_labels() -> None:
    data = _tiny_graph()
    data.batch_y[data.val_mask] = torch.tensor([1, 1, 1])
    data.batch_y[data.test_mask] = torch.tensor([1, 1, 1])

    assert calculate_pos_weight(data) == 2.0


def test_normalization_excludes_validation_and_test_batch_nodes() -> None:
    data = _tiny_graph()
    data.x[data.val_mask | data.test_mask] = 1000.0
    normalized, mean, std = normalize_graph_features(data)
    expected_mask = data.actor_mask | data.train_mask

    assert torch.allclose(mean, data.x[expected_mask].mean(dim=0))
    assert torch.all(std > 0)
    assert torch.isfinite(normalized).all()


def test_probability_prediction_and_threshold_domains_are_deterministic() -> None:
    data = _tiny_graph()
    model = GraphSAGEBatchClassifier(5, 8, 2, 0.0)
    with torch.no_grad():
        probabilities = torch.sigmoid(model(data.x, data.edge_index))
    threshold_1, metrics_1 = select_probability_threshold(
        data.batch_y[data.val_mask].numpy(),
        probabilities[data.val_mask].numpy(),
        [0.2, 0.5, 0.8],
    )
    threshold_2, metrics_2 = select_probability_threshold(
        data.batch_y[data.val_mask].numpy(),
        probabilities[data.val_mask].numpy(),
        [0.2, 0.5, 0.8],
    )
    predictions = (probabilities >= threshold_1).long()

    assert torch.all((probabilities >= 0) & (probabilities <= 1))
    assert set(predictions.tolist()).issubset({0, 1})
    assert threshold_1 == threshold_2
    assert metrics_1 == metrics_2


def test_train_candidate_learns_and_returns_valid_best_epoch() -> None:
    data = _tiny_graph()
    x_normalized, _, _ = normalize_graph_features(data)
    training_config = _training_config()
    training_config["pos_weight"] = calculate_pos_weight(data)

    result = train_graphsage_candidate(
        data,
        x_normalized,
        training_config["search_candidates"][0],
        training_config,
        seed=11,
    )

    assert 1 <= result["best_epoch"] <= len(result["history"])
    assert result["best_train_loss"] < result["initial_train_loss"]


def test_candidate_selection_uses_validation_metrics_only() -> None:
    candidates = [
        {
            "configuration": {"hidden_dim": 8, "num_layers": 2},
            "best_epoch": 4,
            "validation_metrics": {"f1": 0.7, "pr_auc": 0.8, "recall": 0.6},
            "test_metrics": {"f1": 1.0},
        },
        {
            "configuration": {"hidden_dim": 8, "num_layers": 2},
            "best_epoch": 5,
            "validation_metrics": {"f1": 0.8, "pr_auc": 0.7, "recall": 0.6},
            "test_metrics": {"f1": 0.0},
        },
    ]

    assert select_best_candidate(candidates) is candidates[1]
    assert "test" not in inspect.signature(select_best_candidate).parameters


def test_same_seed_produces_identical_candidate_predictions() -> None:
    data = _tiny_graph()
    x_normalized, _, _ = normalize_graph_features(data)
    training_config = _training_config()
    training_config["pos_weight"] = calculate_pos_weight(data)

    first = train_graphsage_candidate(
        data,
        x_normalized,
        training_config["search_candidates"][0],
        training_config,
        seed=13,
    )
    second = train_graphsage_candidate(
        data,
        x_normalized,
        training_config["search_candidates"][0],
        training_config,
        seed=13,
    )
    with torch.no_grad():
        first_prob = torch.sigmoid(first["model"](x_normalized, data.edge_index))
        second_prob = torch.sigmoid(second["model"](x_normalized, data.edge_index))

    assert first["selected_threshold"] == second["selected_threshold"]
    assert torch.allclose(first_prob, second_prob)


def test_checkpoint_roundtrip_reproduces_predictions(tmp_path: Path) -> None:
    data = _tiny_graph()
    x_normalized, mean, std = normalize_graph_features(data)
    training_config = _training_config()
    training_config["pos_weight"] = calculate_pos_weight(data)
    result = train_graphsage_candidate(
        data,
        x_normalized,
        training_config["search_candidates"][0],
        training_config,
        seed=17,
    )
    checkpoint_path = tmp_path / "model_sage.pt"
    torch.save(
        {
            "state_dict": result["state_dict"],
            "input_dim": 5,
            "hidden_dim": 8,
            "num_layers": 2,
            "dropout": 0.0,
            "selected_threshold": result["selected_threshold"],
            "normalization_mean": mean,
            "normalization_std": std,
            "best_epoch": result["best_epoch"],
            "seed": 17,
            "node_feature_names": _metadata()["node_feature_names"],
        },
        checkpoint_path,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    reloaded = GraphSAGEBatchClassifier(
        checkpoint["input_dim"],
        checkpoint["hidden_dim"],
        checkpoint["num_layers"],
        checkpoint["dropout"],
    )
    reloaded.load_state_dict(checkpoint["state_dict"])

    with torch.no_grad():
        original = torch.sigmoid(result["model"](x_normalized, data.edge_index))
        restored = torch.sigmoid(reloaded(x_normalized, data.edge_index))
    assert torch.allclose(original, restored)


def test_prediction_and_risk_exports_have_expected_columns() -> None:
    data = _tiny_graph()
    probabilities = torch.linspace(0.1, 0.9, data.num_nodes)
    predictions = build_gnn_predictions(data, _entity_index(), probabilities, 0.5)
    risk_scores = predictions[
        ["batch_id", "graph_index", "split", "gnn_probability", "gnn_prediction"]
    ].rename(columns={"gnn_probability": "gnn_risk_score"})

    assert len(predictions) == int(data.batch_mask.sum())
    assert predictions["batch_id"].is_unique
    assert {
        "true_source_node_id",
        "attack_types",
        "inspection_priority",
    }.isdisjoint(predictions.columns)
    assert "y_true" not in risk_scores.columns
    assert {
        "true_source_node_id",
        "attack_types",
        "inspection_priority",
    }.isdisjoint(risk_scores.columns)


def test_entity_embeddings_have_one_row_per_graph_node() -> None:
    data = _tiny_graph()
    model = GraphSAGEBatchClassifier(5, 8, 2, 0.0)

    embeddings = model.encode(data.x, data.edge_index)

    assert embeddings.shape == (data.num_nodes, 8)


def test_run_graphsage_writes_required_outputs_without_attack_manifest(
    tmp_path: Path,
) -> None:
    data = _tiny_graph()
    config = _temp_config(tmp_path, data)

    result = run_graphsage(config)
    payload = json.loads(Path(result["output_paths"]["json"]).read_text())
    predictions = pd.read_csv(result["output_paths"]["predictions"])
    risk_scores = pd.read_csv(result["output_paths"]["risk_scores"])
    embeddings = torch.load(
        result["output_paths"]["embeddings"],
        map_location="cpu",
        weights_only=False,
    )

    for key in [
        "project",
        "task",
        "positive_class",
        "model",
        "protocol",
        "seed",
        "device",
        "graph",
        "split_counts",
        "positive_counts",
        "selected_configuration",
        "best_epoch",
        "selected_threshold",
        "pos_weight",
        "validation_metrics",
        "test_metrics",
        "candidate_validation_summary",
        "training_time_seconds",
        "test_used_for_model_selection",
        "attack_manifest_read",
        "label_leakage_check_passed",
    ]:
        assert key in payload
    assert payload["attack_manifest_read"] is False
    assert payload["test_used_for_model_selection"] is False
    assert len(predictions) == 12
    assert "y_true" not in risk_scores.columns
    assert embeddings["embeddings"].shape[0] == data.num_nodes
    assert not (Path(config["paths"]["data_dir"]) / "attack_manifest.csv").exists()


@pytest.mark.parametrize(
    "feature_name",
    ["batch_authenticity", "true_source_node_id"],
)
def test_leakage_feature_validation_rejects_ground_truth_names(
    feature_name: str,
) -> None:
    with pytest.raises(ValueError, match="leaks"):
        validate_gnn_feature_names(["safe_feature", feature_name])


def test_validate_gnn_graph_rejects_leakage_feature_name() -> None:
    data = _tiny_graph()
    metadata = {"node_feature_names": ["batch_authenticity"] + [f"f{i}" for i in range(4)]}

    with pytest.raises(ValueError, match="leaks"):
        validate_gnn_graph(data, _entity_index(), metadata)


def test_validate_gnn_graph_rejects_actor_in_train_mask() -> None:
    data = _tiny_graph()
    data.train_mask[0] = True

    with pytest.raises(ValueError, match="batch nodes"):
        validate_gnn_graph(data, _entity_index(), _metadata())


def test_validate_gnn_graph_accepts_tiny_fixture() -> None:
    validate_gnn_graph(_tiny_graph(), _entity_index(), _metadata())
