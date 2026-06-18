"""GraphSAGE training utilities for batch-authenticity classification."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv

from src.models.baselines import compute_binary_metrics, select_probability_threshold


BANNED_GNN_FEATURE_SUBSTRINGS = {
    "label",
    "target",
    "authenticity",
    "true_source",
    "inspection_priority",
    "attack_type",
    "risk_category",
    "compromised",
    "counterfeit",
    "fraud",
}


class GraphSAGEBatchClassifier(nn.Module):
    """Full-batch GraphSAGE classifier returning one logit per graph node."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)

        convs: list[SAGEConv] = [SAGEConv(self.input_dim, self.hidden_dim)]
        for _ in range(1, self.num_layers):
            convs.append(SAGEConv(self.hidden_dim, self.hidden_dim))
        self.convs = nn.ModuleList(convs)
        self.activation = nn.ReLU()
        self.dropout_layer = nn.Dropout(self.dropout)
        self.classifier = nn.Linear(self.hidden_dim, 1)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return a hidden embedding for every graph entity."""
        hidden = x
        for index, conv in enumerate(self.convs):
            hidden = conv(hidden, edge_index)
            hidden = self.activation(hidden)
            if index < len(self.convs) - 1:
                hidden = self.dropout_layer(hidden)
        return hidden

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return one binary-classification logit per graph entity."""
        hidden = self.encode(x, edge_index)
        return self.classifier(hidden).squeeze(-1)


def set_random_seeds(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for deterministic CPU runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate_gnn_graph(
    data: Data,
    entity_index_df: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """Validate graph shape, masks, labels, feature names, and entity mapping."""
    if data.x.ndim != 2:
        raise ValueError("data.x must be a two-dimensional feature matrix.")
    if data.edge_index.ndim != 2 or data.edge_index.shape[0] != 2:
        raise ValueError("data.edge_index must have shape [2, E].")
    node_count = int(data.x.shape[0])
    for name in [
        "actor_mask",
        "batch_mask",
        "batch_y",
        "train_mask",
        "val_mask",
        "test_mask",
    ]:
        value = getattr(data, name)
        if int(value.shape[0]) != node_count:
            raise ValueError(f"{name} length must match data.x rows.")

    actor_mask = data.actor_mask.bool()
    batch_mask = data.batch_mask.bool()
    train_mask = data.train_mask.bool()
    val_mask = data.val_mask.bool()
    test_mask = data.test_mask.bool()
    split_union = train_mask | val_mask | test_mask

    if (train_mask & ~batch_mask).any() or (val_mask & ~batch_mask).any() or (
        test_mask & ~batch_mask
    ).any():
        raise ValueError("Train, validation, and test masks may contain only batch nodes.")
    if (actor_mask & split_union).any():
        raise ValueError("Actor nodes must be false in all batch split masks.")
    if (train_mask & val_mask).any() or (train_mask & test_mask).any() or (
        val_mask & test_mask
    ).any():
        raise ValueError("Train, validation, and test masks must be mutually exclusive.")
    if not torch.equal(split_union, batch_mask):
        raise ValueError("Train, validation, and test masks must cover all batch nodes.")

    batch_y = data.batch_y
    if not torch.equal(batch_y[actor_mask], torch.full_like(batch_y[actor_mask], -1)):
        raise ValueError("batch_y must be -1 for actor nodes.")
    batch_labels = batch_y[batch_mask]
    if not torch.isin(batch_labels, torch.tensor([0, 1], device=batch_labels.device)).all():
        raise ValueError("batch_y must be 0 or 1 for all batch nodes.")
    for split_name, mask in {
        "train": train_mask,
        "val": val_mask,
        "test": test_mask,
    }.items():
        labels = set(batch_y[mask].cpu().tolist())
        if labels != {0, 1}:
            raise ValueError(f"{split_name} split must contain both classes.")

    if not torch.isfinite(data.x).all():
        raise ValueError("data.x contains NaN or infinity.")

    feature_names = get_node_feature_names(data, metadata)
    if len(feature_names) != int(data.x.shape[1]):
        raise ValueError("Node feature-name count must match data.x columns.")
    validate_gnn_feature_names(feature_names)

    if "graph_index" not in entity_index_df.columns:
        raise ValueError("entity_index.csv must contain graph_index.")
    if len(entity_index_df) != node_count:
        raise ValueError("entity_index row count must match graph node count.")
    graph_indices = entity_index_df["graph_index"].astype(int)
    if graph_indices.duplicated().any():
        raise ValueError("entity_index graph_index values must be unique.")
    if set(graph_indices) != set(range(node_count)):
        raise ValueError("entity_index graph_index values must match graph positions.")


def validate_split_file_against_graph(
    data: Data,
    entity_index_df: pd.DataFrame,
    splits_df: pd.DataFrame,
) -> None:
    """Check that batch_splits.csv agrees with graph split masks."""
    if set(splits_df.columns) != {"batch_id", "split"}:
        raise ValueError("batch_splits.csv must contain batch_id and split.")
    if splits_df["batch_id"].duplicated().any():
        raise ValueError("batch_splits.csv contains duplicate batch_id values.")
    unknown = set(splits_df["split"]) - {"train", "val", "test"}
    if unknown:
        raise ValueError(f"Unknown split values: {sorted(unknown)}")

    batch_entities = entity_index_df.loc[
        entity_index_df["entity_type"] == "batch",
        ["graph_index", "entity_id"],
    ].copy()
    batch_entities["graph_index"] = batch_entities["graph_index"].astype(int)
    split_lookup = splits_df.set_index("batch_id")["split"].to_dict()
    if set(batch_entities["entity_id"]) != set(split_lookup):
        raise ValueError("batch_splits.csv must contain exactly the batch nodes.")

    mask_by_split = {
        "train": data.train_mask.bool(),
        "val": data.val_mask.bool(),
        "test": data.test_mask.bool(),
    }
    for split_name, mask in mask_by_split.items():
        graph_indices = set(batch_entities.loc[
            batch_entities["entity_id"].map(split_lookup) == split_name,
            "graph_index",
        ])
        mask_indices = set(torch.where(mask)[0].cpu().tolist())
        if graph_indices != mask_indices:
            raise ValueError(f"batch_splits.csv does not match {split_name} mask.")


def validate_gnn_feature_names(feature_names: Iterable[str]) -> None:
    """Raise when graph feature names include ground-truth leakage fields."""
    for feature_name in feature_names:
        normalized = str(feature_name).strip().lower()
        for substring in BANNED_GNN_FEATURE_SUBSTRINGS:
            if substring in normalized:
                raise ValueError(f"Feature leaks target or attack field: {feature_name}")


def get_node_feature_names(data: Data, metadata: dict[str, Any]) -> list[str]:
    """Read node feature names from metadata or the graph object."""
    if "node_feature_names" in metadata:
        return [str(value) for value in metadata["node_feature_names"]]
    feature_names = getattr(data, "node_feature_names", [])
    return [str(value) for value in feature_names]


def normalize_graph_features(
    data: Data,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize using actor nodes plus training batch nodes only."""
    normalization_mask = data.actor_mask.bool() | data.train_mask.bool()
    if int(normalization_mask.sum().item()) == 0:
        raise ValueError("Normalization mask is empty.")
    x = data.x.detach().clone().float()
    mean = x[normalization_mask].mean(dim=0)
    std = x[normalization_mask].std(dim=0, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    normalized = (x - mean) / std
    if not torch.isfinite(normalized).all():
        raise ValueError("Normalized graph features contain NaN or infinity.")
    return normalized, mean, std


def calculate_pos_weight(data: Data) -> float:
    """Calculate BCE positive weight from training batch labels only."""
    train_labels = data.batch_y[data.train_mask.bool()]
    positive_count = int((train_labels == 1).sum().item())
    negative_count = int((train_labels == 0).sum().item())
    if positive_count == 0 or negative_count == 0:
        raise ValueError("Training split must contain both classes for pos_weight.")
    return float(negative_count / positive_count)


def train_graphsage_candidate(
    data: Data,
    x_normalized: torch.Tensor,
    candidate_config: dict[str, Any],
    training_config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Train one GraphSAGE candidate using train and validation labels only."""
    set_random_seeds(seed)
    model_config = _merged_model_config(candidate_config, training_config)
    model = GraphSAGEBatchClassifier(
        input_dim=int(x_normalized.shape[1]),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        dropout=float(model_config["dropout"]),
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(model_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    pos_weight = (
        torch.tensor([float(training_config["pos_weight"])], dtype=torch.float32)
        if bool(training_config.get("use_pos_weight", True))
        else None
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    train_mask = data.train_mask.bool()
    val_mask = data.val_mask.bool()
    train_targets = data.batch_y[train_mask].float()
    val_targets = data.batch_y[val_mask].cpu().numpy().astype(int)
    edge_index = data.edge_index
    threshold_candidates = list(training_config["threshold_candidates"])
    patience = int(training_config["patience"])
    min_delta = float(training_config["min_delta"])
    gradient_clip_norm = float(training_config["gradient_clip_norm"])

    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, int(training_config["epochs"]) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_normalized, edge_index)
        loss = loss_fn(logits[train_mask], train_targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_normalized, edge_index)
            val_probabilities = torch.sigmoid(val_logits[val_mask]).cpu().numpy()
        threshold, metrics = select_probability_threshold(
            val_targets,
            val_probabilities,
            threshold_candidates,
        )
        row = {
            "epoch": int(epoch),
            "train_loss": float(loss.item()),
            "validation_f1": float(metrics["f1"]),
            "validation_precision": float(metrics["precision"]),
            "validation_recall": float(metrics["recall"]),
            "validation_roc_auc": float(metrics["roc_auc"]),
            "validation_pr_auc": float(metrics["pr_auc"]),
            "validation_threshold": float(threshold),
        }
        history.append(row)
        candidate_epoch = {
            "configuration": dict(model_config),
            "best_epoch": int(epoch),
            "selected_threshold": float(threshold),
            "validation_metrics": metrics,
        }
        if _is_better_epoch(candidate_epoch, best, min_delta):
            best = candidate_epoch
            best_state = _clone_state_dict(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best is None or best_state is None:
        raise ValueError("GraphSAGE candidate produced no validation result.")
    model.load_state_dict(best_state)
    return {
        "model": model,
        "state_dict": best_state,
        "configuration": best["configuration"],
        "best_epoch": best["best_epoch"],
        "selected_threshold": best["selected_threshold"],
        "validation_metrics": best["validation_metrics"],
        "history": history,
        "epochs_ran": len(history),
        "initial_train_loss": float(history[0]["train_loss"]),
        "best_train_loss": float(min(row["train_loss"] for row in history)),
    }


def select_best_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Select a trained candidate using validation metrics only."""
    if not candidates:
        raise ValueError("No GraphSAGE candidates supplied.")
    best = candidates[0]
    for candidate in candidates[1:]:
        if _candidate_selection_key(candidate) > _candidate_selection_key(best):
            best = candidate
    return best


def evaluate_gnn_metrics(
    data: Data,
    probabilities: torch.Tensor,
    mask: torch.Tensor,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate binary metrics for one batch-node split mask."""
    y_true = data.batch_y[mask.bool()].cpu().numpy().astype(int)
    y_probability = probabilities[mask.bool()].cpu().numpy().astype(float)
    y_pred = (y_probability >= float(threshold)).astype(int)
    return compute_binary_metrics(y_true, y_pred, y_probability)


def build_gnn_predictions(
    data: Data,
    entity_index_df: pd.DataFrame,
    probabilities: torch.Tensor,
    threshold: float,
) -> pd.DataFrame:
    """Create one prediction row per batch node."""
    split_values = np.full(int(data.x.shape[0]), "", dtype=object)
    split_values[torch.where(data.train_mask.bool())[0].cpu().numpy()] = "train"
    split_values[torch.where(data.val_mask.bool())[0].cpu().numpy()] = "val"
    split_values[torch.where(data.test_mask.bool())[0].cpu().numpy()] = "test"

    batch_entities = entity_index_df.loc[
        entity_index_df["entity_type"] == "batch",
        ["graph_index", "entity_id"],
    ].copy()
    batch_entities["graph_index"] = batch_entities["graph_index"].astype(int)
    batch_entities = batch_entities.sort_values("graph_index")
    graph_indices = batch_entities["graph_index"].to_numpy(dtype=int)
    graph_index_tensor = torch.as_tensor(graph_indices.copy(), dtype=torch.long)
    batch_probabilities = probabilities[graph_index_tensor].cpu().numpy().astype(float)
    predictions = (batch_probabilities >= float(threshold)).astype(int)
    return pd.DataFrame(
        {
            "batch_id": batch_entities["entity_id"].astype(str).to_numpy(),
            "graph_index": graph_indices,
            "split": split_values[graph_indices],
            "y_true": data.batch_y[graph_index_tensor].cpu().numpy().astype(int),
            "gnn_probability": batch_probabilities,
            "gnn_prediction": predictions,
        }
    )


def run_graphsage(config: dict[str, Any]) -> dict[str, Any]:
    """Train, evaluate, and save the Day 9 GraphSAGE classifier."""
    start = time.perf_counter()
    seed = int(config["project"]["seed"])
    set_random_seeds(seed)

    graph_config = config["graph"]
    results_dir = Path(config["paths"]["results_dir"])
    data_dir = Path(config["paths"]["data_dir"])
    required_paths = {
        "graph": Path(graph_config["graph_path"]),
        "entity_index": Path(graph_config["entity_index_path"]),
        "splits": Path(graph_config["splits_path"]),
        "metadata": Path(graph_config["metadata_path"]),
    }
    for label, path in required_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required GNN input not found ({label}): {path}")

    data = torch.load(required_paths["graph"], map_location="cpu", weights_only=False)
    entity_index_df = pd.read_csv(required_paths["entity_index"])
    splits_df = pd.read_csv(required_paths["splits"])
    metadata = json.loads(required_paths["metadata"].read_text(encoding="utf-8"))
    validate_gnn_graph(data, entity_index_df, metadata)
    validate_split_file_against_graph(data, entity_index_df, splits_df)

    x_normalized, normalization_mean, normalization_std = normalize_graph_features(data)
    pos_weight = calculate_pos_weight(data)
    training_config = dict(config["models"]["gnn"])
    training_config["pos_weight"] = pos_weight
    candidates = list(training_config.get("search_candidates") or [training_config])

    trained_candidates = [
        train_graphsage_candidate(
            data,
            x_normalized,
            candidate,
            training_config,
            seed,
        )
        for candidate in candidates
    ]
    selected = select_best_candidate(trained_candidates)
    model = GraphSAGEBatchClassifier(
        input_dim=int(x_normalized.shape[1]),
        hidden_dim=int(selected["configuration"]["hidden_dim"]),
        num_layers=int(selected["configuration"]["num_layers"]),
        dropout=float(selected["configuration"]["dropout"]),
    )
    model.load_state_dict(selected["state_dict"])
    model.eval()
    with torch.no_grad():
        logits = model(x_normalized, data.edge_index)
        probabilities = torch.sigmoid(logits)
        embeddings = model.encode(x_normalized, data.edge_index)

    selected_threshold = float(selected["selected_threshold"])
    validation_metrics = evaluate_gnn_metrics(
        data,
        probabilities,
        data.val_mask,
        selected_threshold,
    )
    test_metrics = evaluate_gnn_metrics(
        data,
        probabilities,
        data.test_mask,
        selected_threshold,
    )
    predictions = build_gnn_predictions(
        data,
        entity_index_df,
        probabilities,
        selected_threshold,
    )
    validate_gnn_prediction_output(
        predictions,
        expected_count=int(data.batch_mask.sum().item()),
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    history = pd.DataFrame(selected["history"])
    history_path = results_dir / "gnn_sage_history.csv"
    prediction_path = results_dir / "gnn_sage_predictions.csv"
    risk_path = data_dir / "batch_risk_scores.csv"
    checkpoint_path = results_dir / "model_sage.pt"
    embeddings_path = data_dir / "entity_embeddings.pt"
    json_path = results_dir / "gnn_sage.json"

    predictions.to_csv(prediction_path, index=False)
    predictions[
        ["batch_id", "graph_index", "split", "gnn_probability", "gnn_prediction"]
    ].rename(columns={"gnn_probability": "gnn_risk_score"}).to_csv(
        risk_path,
        index=False,
    )
    history.to_csv(history_path, index=False)
    node_feature_names = get_node_feature_names(data, metadata)
    torch.save(
        {
            "state_dict": selected["state_dict"],
            "input_dim": int(x_normalized.shape[1]),
            "hidden_dim": int(selected["configuration"]["hidden_dim"]),
            "num_layers": int(selected["configuration"]["num_layers"]),
            "dropout": float(selected["configuration"]["dropout"]),
            "selected_threshold": selected_threshold,
            "normalization_mean": normalization_mean.cpu(),
            "normalization_std": normalization_std.cpu(),
            "best_epoch": int(selected["best_epoch"]),
            "seed": seed,
            "node_feature_names": node_feature_names,
        },
        checkpoint_path,
    )
    torch.save(
        {
            "embeddings": embeddings.detach().cpu(),
            "entity_count": int(embeddings.shape[0]),
            "embedding_dim": int(embeddings.shape[1]),
            "seed": seed,
        },
        embeddings_path,
    )

    output = _result_payload(
        config=config,
        data=data,
        selected=selected,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        trained_candidates=trained_candidates,
        training_time_seconds=time.perf_counter() - start,
        pos_weight=pos_weight,
        node_feature_count=int(x_normalized.shape[1]),
    )
    json_path.write_text(json.dumps(output, indent=2, sort_keys=True), encoding="utf-8")
    output["output_paths"] = {
        "json": str(json_path),
        "predictions": str(prediction_path),
        "risk_scores": str(risk_path),
        "history": str(history_path),
        "checkpoint": str(checkpoint_path),
        "embeddings": str(embeddings_path),
    }
    output["prediction_shape"] = [int(predictions.shape[0]), int(predictions.shape[1])]
    output["embedding_shape"] = [int(embeddings.shape[0]), int(embeddings.shape[1])]
    return output


def validate_gnn_prediction_output(
    predictions: pd.DataFrame,
    expected_count: int | None = None,
) -> None:
    """Validate prediction export columns and value domains."""
    required = {
        "batch_id",
        "graph_index",
        "split",
        "y_true",
        "gnn_probability",
        "gnn_prediction",
    }
    if set(predictions.columns) != required:
        raise ValueError("GNN prediction output has unexpected columns.")
    if len(predictions) == 0:
        raise ValueError("GNN prediction output must contain batch rows.")
    if expected_count is not None and len(predictions) != int(expected_count):
        raise ValueError("GNN prediction output must contain one row per batch node.")
    if not predictions["batch_id"].is_unique:
        raise ValueError("GNN prediction output batch_id values must be unique.")
    if not predictions["gnn_probability"].between(0.0, 1.0).all():
        raise ValueError("GNN probabilities must be between 0 and 1.")
    if not set(predictions["gnn_prediction"]).issubset({0, 1}):
        raise ValueError("GNN predictions must be 0 or 1.")
    forbidden = {"true_source_node_id", "attack_types", "inspection_priority"}
    if forbidden.intersection(predictions.columns):
        raise ValueError("GNN prediction output contains ground-truth-only fields.")


def _merged_model_config(
    candidate_config: dict[str, Any],
    training_config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "hidden_dim": int(candidate_config.get("hidden_dim", training_config["hidden_dim"])),
        "num_layers": int(candidate_config.get("num_layers", training_config["num_layers"])),
        "dropout": float(candidate_config.get("dropout", training_config["dropout"])),
        "learning_rate": float(
            candidate_config.get("learning_rate", training_config["learning_rate"])
        ),
    }


def _clone_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.state_dict().items()
    }


def _is_better_epoch(
    candidate: dict[str, Any],
    best: dict[str, Any] | None,
    min_delta: float,
) -> bool:
    if best is None:
        return True
    metrics = candidate["validation_metrics"]
    best_metrics = best["validation_metrics"]
    if metrics["f1"] > best_metrics["f1"] + min_delta:
        return True
    if abs(metrics["f1"] - best_metrics["f1"]) > min_delta:
        return False
    if metrics["pr_auc"] != best_metrics["pr_auc"]:
        return metrics["pr_auc"] > best_metrics["pr_auc"]
    if metrics["recall"] != best_metrics["recall"]:
        return metrics["recall"] > best_metrics["recall"]
    return int(candidate["best_epoch"]) < int(best["best_epoch"])


def _candidate_selection_key(candidate: dict[str, Any]) -> tuple[float, float, float, int, int, int]:
    metrics = candidate["validation_metrics"]
    configuration = candidate["configuration"]
    return (
        float(metrics["f1"]),
        float(metrics["pr_auc"]),
        float(metrics["recall"]),
        -int(configuration["num_layers"]),
        -int(configuration["hidden_dim"]),
        -int(candidate["best_epoch"]),
    )


def _split_counts(data: Data) -> dict[str, int]:
    return {
        "train": int(data.train_mask.sum().item()),
        "val": int(data.val_mask.sum().item()),
        "test": int(data.test_mask.sum().item()),
    }


def _positive_counts(data: Data) -> dict[str, int]:
    return {
        split_name: int((data.batch_y[mask.bool()] == 1).sum().item())
        for split_name, mask in {
            "train": data.train_mask,
            "val": data.val_mask,
            "test": data.test_mask,
        }.items()
    }


def _candidate_summary(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "configuration": _jsonable(candidate["configuration"]),
            "best_epoch": int(candidate["best_epoch"]),
            "selected_threshold": float(candidate["selected_threshold"]),
            "validation_metrics": _jsonable(candidate["validation_metrics"]),
            "epochs_ran": int(candidate["epochs_ran"]),
        }
        for candidate in candidates
    ]


def _result_payload(
    config: dict[str, Any],
    data: Data,
    selected: dict[str, Any],
    validation_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    trained_candidates: list[dict[str, Any]],
    training_time_seconds: float,
    pos_weight: float,
    node_feature_count: int,
) -> dict[str, Any]:
    return {
        "project": config["project"]["name"],
        "task": "batch_authenticity",
        "positive_class": "counterfeit",
        "model": "GraphSAGE",
        "protocol": "transductive_full_graph",
        "seed": int(config["project"]["seed"]),
        "device": "cpu",
        "graph": {
            "node_count": int(data.x.shape[0]),
            "edge_count": int(data.edge_index.shape[1]),
            "feature_count": int(node_feature_count),
            "actor_count": int(data.actor_mask.sum().item()),
            "batch_count": int(data.batch_mask.sum().item()),
        },
        "split_counts": _split_counts(data),
        "positive_counts": _positive_counts(data),
        "selected_configuration": _jsonable(selected["configuration"]),
        "best_epoch": int(selected["best_epoch"]),
        "selected_threshold": float(selected["selected_threshold"]),
        "pos_weight": float(pos_weight),
        "validation_metrics": _jsonable(validation_metrics),
        "test_metrics": _jsonable(test_metrics),
        "candidate_validation_summary": _candidate_summary(trained_candidates),
        "training_time_seconds": float(training_time_seconds),
        "test_used_for_model_selection": False,
        "attack_manifest_read": False,
        "label_leakage_check_passed": True,
    }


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
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value
