"""Graph and fair tabular feature builders."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data


BANNED_FEATURE_NAMES = {
    "node_risk_label",
    "edge_risk_label",
    "batch_authenticity",
    "true_source_node_id",
    "inspection_priority",
    "risk_categories",
    "attack_types",
    "attack_type",
    "compromised",
    "is_counterfeit",
    "fraud",
    "target",
    "label",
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
    "fraud",
    "is_counterfeit",
}

RAW_ID_FEATURE_NAMES = {
    "serialization_id",
    "declared_manufacturer",
    "event_id",
    "shipment_id",
    "node_id",
    "notes",
}

EDGE_TYPE_MAPPING = {
    "supply_forward": 0,
    "supply_reverse": 1,
    "batch_to_actor": 2,
    "actor_to_batch": 3,
}


def build_actor_features(
    nodes_df: pd.DataFrame,
    supply_edges_df: pd.DataFrame,
    events_df: pd.DataFrame,
    violations_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build actor-node features from operational sources only."""
    nodes = nodes_df.sort_values("node_id").reset_index(drop=True).copy()
    actor_features = pd.DataFrame({"entity_id": nodes["node_id"]})

    role_categories = sorted(nodes["role"].dropna().astype(str).unique())
    region_categories = sorted(nodes["region"].dropna().astype(str).unique())
    license_categories = sorted(nodes["license_status"].dropna().astype(str).unique())

    for category in role_categories:
        actor_features[f"role_{_safe_name(category)}"] = (
            nodes["role"].astype(str) == category
        ).astype(float)
    for category in region_categories:
        actor_features[f"region_{_safe_name(category)}"] = (
            nodes["region"].astype(str) == category
        ).astype(float)
    for category in license_categories:
        actor_features[f"license_status_{_safe_name(category)}"] = (
            nodes["license_status"].astype(str) == category
        ).astype(float)

    for column in ["years_active", "past_violation_count", "reputation_score"]:
        actor_features[column] = pd.to_numeric(nodes[column], errors="coerce").fillna(0.0)

    in_degree = supply_edges_df.groupby("target").size()
    out_degree = supply_edges_df.groupby("source").size()
    actor_features["in_degree"] = nodes["node_id"].map(in_degree).fillna(0.0)
    actor_features["out_degree"] = nodes["node_id"].map(out_degree).fillna(0.0)
    actor_features["total_degree"] = (
        actor_features["in_degree"] + actor_features["out_degree"]
    )

    events = _normalize_events(events_df)
    event_group = events.groupby("node_id", dropna=False)
    actor_features["handled_batch_count"] = nodes["node_id"].map(
        event_group["batch_id"].nunique()
    ).fillna(0.0)
    actor_features["event_count"] = nodes["node_id"].map(event_group.size()).fillna(0.0)
    actor_features["shipment_count"] = nodes["node_id"].map(
        events.loc[events["shipment_id"] != ""].groupby("node_id")["shipment_id"].nunique()
    ).fillna(0.0)
    actor_features["mean_temperature_c"] = nodes["node_id"].map(
        event_group["temperature_c"].mean()
    ).fillna(0.0)
    actor_features["total_scan_count"] = nodes["node_id"].map(
        event_group["scan_count"].sum()
    ).fillna(0.0)

    actor_features = _append_violation_counts(
        actor_features,
        key_column="entity_id",
        lookup_column="node_id",
        violations_df=violations_df,
        include_severity=False,
    )

    return _finite_numeric_frame(actor_features, id_column="entity_id")


def build_batch_features(
    batches_df: pd.DataFrame,
    events_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    supply_edges_df: pd.DataFrame,
    violations_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build fair tabular batch features without labels or raw IDs."""
    batches = batches_df.sort_values("batch_id").reset_index(drop=True).copy()
    events = _normalize_events(events_df)
    nodes = nodes_df.copy()
    node_lookup = nodes.set_index("node_id")
    node_roles = node_lookup["role"].astype(str).to_dict()
    node_regions = node_lookup["region"].astype(str).to_dict()

    features = pd.DataFrame({"batch_id": batches["batch_id"]})
    features["quantity"] = pd.to_numeric(batches["quantity"], errors="coerce").fillna(0.0)
    manufactured = pd.to_datetime(batches["manufacturing_date"], errors="coerce")
    expiry = pd.to_datetime(batches["expiry_date"], errors="coerce")
    features["shelf_life_days"] = (expiry - manufactured).dt.days.fillna(0.0)

    drug_categories = sorted(batches["drug_name"].dropna().astype(str).unique())
    for drug in drug_categories:
        features[f"drug_{_safe_name(drug)}"] = (
            batches["drug_name"].astype(str) == drug
        ).astype(float)

    serialization_group_size = batches.groupby("serialization_id")["batch_id"].transform(
        "count"
    )
    features["serialization_group_size"] = serialization_group_size.astype(float)

    event_rows = events.merge(
        nodes[["node_id", "role", "region"]],
        on="node_id",
        how="left",
    )
    event_group = event_rows.groupby("batch_id", sort=False)
    features["event_count"] = batches["batch_id"].map(event_group.size()).fillna(0.0)
    features["unique_actor_count"] = batches["batch_id"].map(
        event_group["node_id"].nunique()
    ).fillna(0.0)
    features["unique_region_count"] = batches["batch_id"].map(
        event_group["region"].nunique()
    ).fillna(0.0)
    journey_duration = event_group["timestamp"].agg(lambda values: _duration_hours(values))
    features["journey_duration_hours"] = batches["batch_id"].map(journey_duration).fillna(
        0.0
    )
    features["shipment_count"] = batches["batch_id"].map(
        event_rows.loc[event_rows["shipment_id"] != ""]
        .groupby("batch_id")["shipment_id"]
        .nunique()
    ).fillna(0.0)
    features["total_scan_count"] = batches["batch_id"].map(
        event_group["scan_count"].sum()
    ).fillna(0.0)
    for aggregate, column_name in [
        ("mean", "mean_temperature_c"),
        ("min", "min_temperature_c"),
        ("max", "max_temperature_c"),
    ]:
        features[column_name] = batches["batch_id"].map(
            getattr(event_group["temperature_c"], aggregate)()
        ).fillna(0.0)

    for event_type in ["manufactured", "dispatched", "received", "inspected", "dispensed"]:
        counts = (
            event_rows.loc[event_rows["event_type"] == event_type]
            .groupby("batch_id")
            .size()
        )
        features[f"{event_type}_event_count"] = batches["batch_id"].map(counts).fillna(0.0)

    for role in ["manufacturer", "distributor", "warehouse", "pharmacy"]:
        counts = event_rows.loc[event_rows["role"] == role].groupby("batch_id").size()
        features[f"{role}_visit_count"] = batches["batch_id"].map(counts).fillna(0.0)

    features = _append_violation_counts(
        features,
        key_column="batch_id",
        lookup_column="batch_id",
        violations_df=violations_df,
        include_severity=True,
    )

    actor_static = nodes.copy()
    actor_static["in_degree"] = actor_static["node_id"].map(
        supply_edges_df.groupby("target").size()
    ).fillna(0.0)
    actor_static["out_degree"] = actor_static["node_id"].map(
        supply_edges_df.groupby("source").size()
    ).fillna(0.0)
    actor_static["total_degree"] = actor_static["in_degree"] + actor_static["out_degree"]

    visited_actors = (
        event_rows[["batch_id", "node_id"]].drop_duplicates().sort_values(["batch_id", "node_id"])
    )
    visited_static = visited_actors.merge(actor_static, on="node_id", how="left")
    visited_group = visited_static.groupby("batch_id", sort=False)
    features["mean_reputation_score"] = batches["batch_id"].map(
        visited_group["reputation_score"].mean()
    ).fillna(0.0)
    features["min_reputation_score"] = batches["batch_id"].map(
        visited_group["reputation_score"].min()
    ).fillna(0.0)
    features["max_past_violation_count"] = batches["batch_id"].map(
        visited_group["past_violation_count"].max()
    ).fillna(0.0)
    features["mean_years_active"] = batches["batch_id"].map(
        visited_group["years_active"].mean()
    ).fillna(0.0)
    visited_static["warning_or_suspended"] = visited_static["license_status"].isin(
        ["warning", "suspended"]
    ).astype(float)
    features["warning_or_suspended_actor_fraction"] = batches["batch_id"].map(
        visited_static.groupby("batch_id")["warning_or_suspended"].mean()
    ).fillna(0.0)
    features["mean_actor_in_degree"] = batches["batch_id"].map(
        visited_group["in_degree"].mean()
    ).fillna(0.0)
    features["mean_actor_out_degree"] = batches["batch_id"].map(
        visited_group["out_degree"].mean()
    ).fillna(0.0)
    features["max_actor_total_degree"] = batches["batch_id"].map(
        visited_group["total_degree"].max()
    ).fillna(0.0)

    one_hop = _one_hop_aggregates(
        batches["batch_id"].tolist(),
        visited_actors,
        actor_static,
        supply_edges_df,
    )
    features = features.merge(one_hop, on="batch_id", how="left")

    return _finite_numeric_frame(features, id_column="batch_id")


def create_batch_splits(
    labels_batches_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Create deterministic stratified batch train/val/test splits."""
    split_config = config["splits"]
    train_ratio = float(split_config["train_ratio"])
    val_ratio = float(split_config["val_ratio"])
    test_ratio = float(split_config["test_ratio"])
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, abs_tol=1e-8):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    labels = labels_batches_df.sort_values("batch_id").reset_index(drop=True)
    batch_ids = labels["batch_id"]
    y = labels["batch_authenticity"].map({"genuine": 0, "counterfeit": 1})
    seed = int(config["project"]["seed"])

    train_ids, temp_ids, y_train, y_temp = train_test_split(
        batch_ids,
        y,
        train_size=train_ratio,
        random_state=seed,
        stratify=y,
    )
    relative_val_ratio = val_ratio / (val_ratio + test_ratio)
    val_ids, test_ids = train_test_split(
        temp_ids,
        train_size=relative_val_ratio,
        random_state=seed,
        stratify=y_temp,
    )

    rows = [
        *[{"batch_id": batch_id, "split": "train"} for batch_id in sorted(train_ids)],
        *[{"batch_id": batch_id, "split": "val"} for batch_id in sorted(val_ids)],
        *[{"batch_id": batch_id, "split": "test"} for batch_id in sorted(test_ids)],
    ]
    return pd.DataFrame(rows).sort_values("batch_id").reset_index(drop=True)


def build_graph(
    nodes_df: pd.DataFrame,
    supply_edges_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    events_df: pd.DataFrame,
    violations_df: pd.DataFrame,
    labels_nodes_df: pd.DataFrame,
    labels_batches_df: pd.DataFrame,
    labels_edges_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[Data, pd.DataFrame, dict[str, Any]]:
    """Build a homogeneous PyG graph and metadata."""
    actor_features = build_actor_features(
        nodes_df,
        supply_edges_df,
        events_df,
        violations_df,
        config,
    )
    batch_features = build_batch_features(
        batches_df,
        events_df,
        nodes_df,
        supply_edges_df,
        violations_df,
        config,
    )

    validate_no_label_leakage(
        batch_features,
        _feature_columns(actor_features, "entity_id"),
        _edge_feature_names(supply_edges_df),
    )

    actors = nodes_df.sort_values("node_id").reset_index(drop=True)
    batches = batches_df.sort_values("batch_id").reset_index(drop=True)
    entity_index = pd.DataFrame(
        [
            *[
                {
                    "graph_index": index,
                    "entity_id": row["node_id"],
                    "entity_type": row["role"],
                }
                for index, row in actors.iterrows()
            ],
            *[
                {
                    "graph_index": len(actors) + index,
                    "entity_id": row["batch_id"],
                    "entity_type": "batch",
                }
                for index, row in batches.iterrows()
            ],
        ]
    )
    entity_to_index = entity_index.set_index("entity_id")["graph_index"].to_dict()
    actor_ids = set(actors["node_id"])
    batch_ids = set(batches["batch_id"])

    entity_type_categories = sorted(entity_index["entity_type"].unique())
    actor_feature_names = _feature_columns(actor_features, "entity_id")
    batch_feature_names = _feature_columns(batch_features, "batch_id")
    entity_type_feature_names = [
        f"entity_type_{_safe_name(category)}" for category in entity_type_categories
    ]
    node_feature_names = sorted(
        set(actor_feature_names + batch_feature_names + entity_type_feature_names)
    )

    x_rows: list[list[float]] = []
    actor_feature_lookup = actor_features.set_index("entity_id").to_dict("index")
    batch_feature_lookup = batch_features.set_index("batch_id").to_dict("index")
    for row in entity_index.to_dict("records"):
        values = {feature: 0.0 for feature in node_feature_names}
        entity_id = row["entity_id"]
        if entity_id in actor_ids:
            values.update(actor_feature_lookup[entity_id])
        elif entity_id in batch_ids:
            values.update(batch_feature_lookup[entity_id])
        values[f"entity_type_{_safe_name(row['entity_type'])}"] = 1.0
        x_rows.append([float(values[feature]) for feature in node_feature_names])

    edges: list[tuple[int, int]] = []
    edge_types: list[int] = []
    edge_attrs: list[list[float]] = []
    edge_y: list[int] = []
    edge_feature_names = _edge_feature_names(supply_edges_df)
    edge_label_lookup = labels_edges_df.set_index("edge_id")["edge_risk_label"].to_dict()

    def add_edge(
        source_id: str,
        target_id: str,
        edge_type_name: str,
        attrs: list[float],
        target_value: int,
    ) -> None:
        source_index = int(entity_to_index[source_id])
        target_index = int(entity_to_index[target_id])
        if source_index == target_index:
            return
        edges.append((source_index, target_index))
        edge_types.append(EDGE_TYPE_MAPPING[edge_type_name])
        edge_attrs.append(attrs)
        edge_y.append(target_value)

    for edge in supply_edges_df.sort_values("edge_id").to_dict("records"):
        attrs = _supply_edge_attrs(edge, supply_edges_df)
        label = int(edge_label_lookup[str(edge["edge_id"])])
        add_edge(str(edge["source"]), str(edge["target"]), "supply_forward", attrs, label)
        if bool(config["graph"]["add_reverse_supply_edges"]):
            add_edge(str(edge["target"]), str(edge["source"]), "supply_reverse", attrs, label)

    zero_edge_attrs = [0.0] * len(edge_feature_names)
    events = _normalize_events(events_df)
    batch_actor_pairs = (
        events[["batch_id", "node_id"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["batch_id", "node_id"])
    )
    for pair in batch_actor_pairs.to_dict("records"):
        batch_id = str(pair["batch_id"])
        node_id = str(pair["node_id"])
        if batch_id not in batch_ids or node_id not in actor_ids:
            continue
        add_edge(batch_id, node_id, "batch_to_actor", zero_edge_attrs, -1)
        if bool(config["graph"]["add_bidirectional_batch_edges"]):
            add_edge(node_id, batch_id, "actor_to_batch", zero_edge_attrs, -1)

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    data = Data(
        x=torch.tensor(x_rows, dtype=torch.float32),
        edge_index=edge_index,
        edge_type=torch.tensor(edge_types, dtype=torch.long),
        edge_attr=torch.tensor(edge_attrs, dtype=torch.float32),
        edge_y=torch.tensor(edge_y, dtype=torch.long),
    )
    actor_mask = entity_index["entity_type"].isin(
        ["manufacturer", "distributor", "warehouse", "pharmacy"]
    ).to_numpy()
    batch_mask = (entity_index["entity_type"] == "batch").to_numpy()
    data.actor_mask = torch.tensor(actor_mask, dtype=torch.bool)
    data.batch_mask = torch.tensor(batch_mask, dtype=torch.bool)

    actor_label_lookup = labels_nodes_df.set_index("node_id")["node_risk_label"].to_dict()
    batch_label_lookup = labels_batches_df.set_index("batch_id")[
        "batch_authenticity"
    ].map({"genuine": 0, "counterfeit": 1}).to_dict()
    actor_y = []
    batch_y = []
    for row in entity_index.to_dict("records"):
        entity_id = row["entity_id"]
        if entity_id in actor_ids:
            actor_y.append(int(actor_label_lookup[entity_id]))
            batch_y.append(-1)
        else:
            actor_y.append(-1)
            batch_y.append(int(batch_label_lookup[entity_id]))
    data.actor_y = torch.tensor(actor_y, dtype=torch.long)
    data.batch_y = torch.tensor(batch_y, dtype=torch.long)

    split_lookup = splits_df.set_index("batch_id")["split"].to_dict()
    data.train_mask = _split_mask(entity_index, split_lookup, "train")
    data.val_mask = _split_mask(entity_index, split_lookup, "val")
    data.test_mask = _split_mask(entity_index, split_lookup, "test")
    data.node_feature_names = node_feature_names
    data.edge_feature_names = edge_feature_names

    metadata = _metadata(
        config=config,
        entity_index=entity_index,
        data=data,
        actor_features=actor_features,
        batch_features=batch_features,
        edge_feature_names=edge_feature_names,
        nodes_df=nodes_df,
        batches_df=batches_df,
        labels_batches_df=labels_batches_df,
        splits_df=splits_df,
        number_of_supply_edges=len(supply_edges_df)
        * (2 if bool(config["graph"]["add_reverse_supply_edges"]) else 1),
        number_of_batch_actor_edges=len(batch_actor_pairs)
        * (2 if bool(config["graph"]["add_bidirectional_batch_edges"]) else 1),
    )

    return data, entity_index, metadata


def save_graph_outputs(
    graph_data: Data,
    entity_index_df: pd.DataFrame,
    batch_features_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    metadata: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """Save graph tensors and graph-builder artifacts."""
    graph_config = config["graph"]
    for key in [
        "graph_path",
        "entity_index_path",
        "batch_features_path",
        "splits_path",
        "metadata_path",
    ]:
        Path(graph_config[key]).parent.mkdir(parents=True, exist_ok=True)

    torch.save(graph_data, graph_config["graph_path"])
    entity_index_df.to_csv(graph_config["entity_index_path"], index=False)
    batch_features_df.to_csv(graph_config["batch_features_path"], index=False)
    splits_df.to_csv(graph_config["splits_path"], index=False)
    with Path(graph_config["metadata_path"]).open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, sort_keys=True)


def validate_no_label_leakage(
    batch_features_df: pd.DataFrame,
    node_feature_names: list[str],
    edge_feature_names: list[str],
) -> None:
    """Raise if any feature name looks like a target, label, or attack key."""
    names = (
        list(batch_features_df.columns)
        + list(node_feature_names)
        + list(edge_feature_names)
    )
    for name in names:
        normalized = _safe_name(name)
        if name == "batch_id":
            continue
        if normalized in BANNED_FEATURE_NAMES:
            raise ValueError(f"Feature name leaks a target field: {name}")
        for substring in BANNED_FEATURE_SUBSTRINGS:
            if substring in normalized:
                raise ValueError(f"Feature name leaks a target field: {name}")


def _normalize_events(events_df: pd.DataFrame) -> pd.DataFrame:
    events = events_df.copy()
    events["related_node_id"] = events["related_node_id"].fillna("").astype(str)
    events["shipment_id"] = events["shipment_id"].fillna("").astype(str)
    events["timestamp"] = pd.to_datetime(events["timestamp"], errors="coerce")
    events["scan_count"] = pd.to_numeric(events["scan_count"], errors="coerce").fillna(0)
    events["temperature_c"] = pd.to_numeric(
        events["temperature_c"], errors="coerce"
    ).fillna(0.0)
    return events


def _append_violation_counts(
    features: pd.DataFrame,
    key_column: str,
    lookup_column: str,
    violations_df: pd.DataFrame,
    include_severity: bool,
) -> pd.DataFrame:
    result = features.copy()
    rule_names = [
        "duplicate_serial_scan",
        "impossible_timestamp_order",
        "missing_handover",
    ]
    for rule_name in rule_names:
        counts = (
            violations_df.loc[violations_df["rule_name"] == rule_name]
            .groupby(lookup_column)
            .size()
        )
        result[f"{rule_name}_violation_count"] = result[key_column].map(counts).fillna(0.0)
    total_counts = violations_df.groupby(lookup_column).size()
    result["total_violation_count"] = result[key_column].map(total_counts).fillna(0.0)
    if include_severity:
        for severity in ["high", "medium"]:
            counts = (
                violations_df.loc[violations_df["severity"] == severity]
                .groupby(lookup_column)
                .size()
            )
            result[f"{severity}_severity_violation_count"] = result[key_column].map(
                counts
            ).fillna(0.0)
    return result


def _one_hop_aggregates(
    batch_ids: list[str],
    visited_actors: pd.DataFrame,
    actor_static: pd.DataFrame,
    supply_edges_df: pd.DataFrame,
) -> pd.DataFrame:
    actor_lookup = actor_static.set_index("node_id")
    undirected_neighbors: dict[str, set[str]] = {}
    for edge in supply_edges_df.to_dict("records"):
        source = str(edge["source"])
        target = str(edge["target"])
        undirected_neighbors.setdefault(source, set()).add(target)
        undirected_neighbors.setdefault(target, set()).add(source)

    visited_by_batch = visited_actors.groupby("batch_id")["node_id"].apply(set).to_dict()
    rows = []
    for batch_id in batch_ids:
        visited = visited_by_batch.get(batch_id, set())
        neighbors = sorted(
            {
                neighbor
                for actor in visited
                for neighbor in undirected_neighbors.get(actor, set())
            }
        )
        neighbor_rows = actor_lookup.loc[
            [neighbor for neighbor in neighbors if neighbor in actor_lookup.index]
        ]
        if neighbor_rows.empty:
            rows.append(
                {
                    "batch_id": batch_id,
                    "unique_one_hop_neighbor_count": 0.0,
                    "mean_one_hop_neighbor_reputation": 0.0,
                    "mean_one_hop_neighbor_past_violation_count": 0.0,
                    "mean_one_hop_neighbor_degree": 0.0,
                }
            )
            continue
        rows.append(
            {
                "batch_id": batch_id,
                "unique_one_hop_neighbor_count": float(len(neighbor_rows)),
                "mean_one_hop_neighbor_reputation": float(
                    neighbor_rows["reputation_score"].mean()
                ),
                "mean_one_hop_neighbor_past_violation_count": float(
                    neighbor_rows["past_violation_count"].mean()
                ),
                "mean_one_hop_neighbor_degree": float(
                    neighbor_rows["total_degree"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def _duration_hours(values: pd.Series) -> float:
    parsed = pd.to_datetime(values, errors="coerce").dropna()
    if parsed.empty:
        return 0.0
    return float((parsed.max() - parsed.min()).total_seconds() / 3600)


def _feature_columns(dataframe: pd.DataFrame, id_column: str) -> list[str]:
    return [column for column in dataframe.columns if column != id_column]


def _finite_numeric_frame(dataframe: pd.DataFrame, id_column: str) -> pd.DataFrame:
    result = dataframe.copy()
    for column in result.columns:
        if column == id_column:
            continue
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)
    numeric = result.drop(columns=[id_column])
    numeric = numeric.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    result[numeric.columns] = numeric
    return result


def _edge_feature_names(supply_edges_df: pd.DataFrame) -> list[str]:
    modes = sorted(supply_edges_df["transport_mode"].dropna().astype(str).unique())
    return [
        "distance_km_normalized",
        "expected_delay_hours_normalized",
        *[f"transport_mode_{_safe_name(mode)}" for mode in modes],
    ]


def _supply_edge_attrs(
    edge: dict[str, Any],
    supply_edges_df: pd.DataFrame,
) -> list[float]:
    modes = sorted(supply_edges_df["transport_mode"].dropna().astype(str).unique())
    max_distance = max(float(supply_edges_df["distance_km"].max()), 1.0)
    max_delay = max(float(supply_edges_df["expected_delay_hours"].max()), 1.0)
    return [
        float(edge["distance_km"]) / max_distance,
        float(edge["expected_delay_hours"]) / max_delay,
        *[1.0 if str(edge["transport_mode"]) == mode else 0.0 for mode in modes],
    ]


def _split_mask(
    entity_index: pd.DataFrame,
    split_lookup: dict[str, str],
    split_name: str,
) -> torch.Tensor:
    values = [
        row["entity_type"] == "batch" and split_lookup.get(row["entity_id"]) == split_name
        for row in entity_index.to_dict("records")
    ]
    return torch.tensor(values, dtype=torch.bool)


def _metadata(
    config: dict[str, Any],
    entity_index: pd.DataFrame,
    data: Data,
    actor_features: pd.DataFrame,
    batch_features: pd.DataFrame,
    edge_feature_names: list[str],
    nodes_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    labels_batches_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    number_of_supply_edges: int,
    number_of_batch_actor_edges: int,
) -> dict[str, Any]:
    split_counts = splits_df["split"].value_counts().sort_index().to_dict()
    labels = labels_batches_df.set_index("batch_id")["batch_authenticity"]
    positive_count_per_split = {}
    for split_name, split_batch_ids in splits_df.groupby("split")["batch_id"]:
        positive_count_per_split[split_name] = int(
            (labels.loc[split_batch_ids] == "counterfeit").sum()
        )
    graph_config = config["graph"]
    return {
        "project_name": config["project"]["name"],
        "seed": int(config["project"]["seed"]),
        "number_of_entities": int(len(entity_index)),
        "number_of_actor_nodes": int((entity_index["entity_type"] != "batch").sum()),
        "number_of_batch_nodes": int((entity_index["entity_type"] == "batch").sum()),
        "number_of_edges": int(data.edge_index.shape[1]),
        "number_of_supply_edges": int(number_of_supply_edges),
        "number_of_batch_actor_edges": int(number_of_batch_actor_edges),
        "node_feature_count": int(data.x.shape[1]),
        "node_feature_names": list(data.node_feature_names),
        "edge_feature_names": edge_feature_names,
        "edge_type_mapping": EDGE_TYPE_MAPPING,
        "role_categories": sorted(nodes_df["role"].dropna().astype(str).unique()),
        "region_categories": sorted(nodes_df["region"].dropna().astype(str).unique()),
        "license_status_categories": sorted(
            nodes_df["license_status"].dropna().astype(str).unique()
        ),
        "drug_categories": sorted(batches_df["drug_name"].dropna().astype(str).unique()),
        "split_counts": {key: int(value) for key, value in split_counts.items()},
        "positive_count_per_split": positive_count_per_split,
        "banned_feature_names": sorted(BANNED_FEATURE_NAMES),
        "input_file_paths": {
            "nodes": str(Path(config["paths"]["data_dir"]) / "nodes.csv"),
            "supply_edges": str(Path(config["paths"]["data_dir"]) / "supply_edges.csv"),
            "batches": str(Path(config["paths"]["data_dir"]) / "batches.csv"),
            "violations": str(Path(config["paths"]["data_dir"]) / "violations.csv"),
        },
        "output_file_paths": {
            "graph": graph_config["graph_path"],
            "entity_index": graph_config["entity_index_path"],
            "batch_features": graph_config["batch_features_path"],
            "splits": graph_config["splits_path"],
            "metadata": graph_config["metadata_path"],
        },
        "actor_feature_count": int(len(_feature_columns(actor_features, "entity_id"))),
        "batch_feature_count": int(len(_feature_columns(batch_features, "batch_id"))),
    }


def _safe_name(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")
