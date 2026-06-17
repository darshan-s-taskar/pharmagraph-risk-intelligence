"""Tests for graph and fair tabular feature construction."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import load_config
from src.graph.builder import (
    EDGE_TYPE_MAPPING,
    RAW_ID_FEATURE_NAMES,
    build_batch_features,
    build_graph,
    create_batch_splits,
    validate_no_label_leakage,
)


@pytest.fixture(scope="module")
def graph_fixture() -> dict[str, Any]:
    config = copy.deepcopy(load_config())
    config["project"]["seed"] = 7
    config["graph"]["add_reverse_supply_edges"] = True
    config["graph"]["add_bidirectional_batch_edges"] = True

    nodes = pd.DataFrame(
        [
            {
                "node_id": "D001",
                "role": "distributor",
                "region": "South",
                "license_status": "warning",
                "years_active": 9,
                "past_violation_count": 2,
                "reputation_score": 0.72,
            },
            {
                "node_id": "M001",
                "role": "manufacturer",
                "region": "North",
                "license_status": "valid",
                "years_active": 20,
                "past_violation_count": 0,
                "reputation_score": 0.95,
            },
            {
                "node_id": "P001",
                "role": "pharmacy",
                "region": "West",
                "license_status": "valid",
                "years_active": 6,
                "past_violation_count": 1,
                "reputation_score": 0.81,
            },
            {
                "node_id": "W001",
                "role": "warehouse",
                "region": "East",
                "license_status": "suspended",
                "years_active": 12,
                "past_violation_count": 3,
                "reputation_score": 0.64,
            },
        ]
    )
    supply_edges = pd.DataFrame(
        [
            {
                "edge_id": "E000001",
                "source": "M001",
                "target": "D001",
                "source_role": "manufacturer",
                "target_role": "distributor",
                "distance_km": 100.0,
                "expected_delay_hours": 10.0,
                "transport_mode": "road",
            },
            {
                "edge_id": "E000002",
                "source": "D001",
                "target": "W001",
                "source_role": "distributor",
                "target_role": "warehouse",
                "distance_km": 200.0,
                "expected_delay_hours": 20.0,
                "transport_mode": "cold_chain",
            },
            {
                "edge_id": "E000003",
                "source": "W001",
                "target": "P001",
                "source_role": "warehouse",
                "target_role": "pharmacy",
                "distance_km": 150.0,
                "expected_delay_hours": 12.0,
                "transport_mode": "air",
            },
        ]
    )

    batches = pd.DataFrame(
        [
            {
                "batch_id": f"B{index:06d}",
                "drug_id": f"DRUG{(index % 2) + 1:03d}",
                "drug_name": "DrugA" if index % 2 else "DrugB",
                "quantity": 100 + index,
                "manufacturing_date": "2025-01-01",
                "expiry_date": "2026-01-01",
                "serialization_id": f"SER{index:08d}",
                "declared_manufacturer": "M001",
            }
            for index in range(1, 11)
        ]
    )

    event_rows = []
    event_id = 1
    for index, batch_id in enumerate(batches["batch_id"], start=1):
        base = pd.Timestamp("2025-01-01") + pd.Timedelta(days=index)
        journey = [
            ("manufactured", base, "M001", "", ""),
            ("dispatched", base + pd.Timedelta(hours=1), "M001", "D001", f"S{index:06d}A"),
            ("received", base + pd.Timedelta(hours=2), "D001", "M001", f"S{index:06d}A"),
            ("inspected", base + pd.Timedelta(hours=2, minutes=10), "D001", "", f"S{index:06d}A"),
            ("dispatched", base + pd.Timedelta(hours=3), "D001", "W001", f"S{index:06d}B"),
            ("received", base + pd.Timedelta(hours=4), "W001", "D001", f"S{index:06d}B"),
            ("dispatched", base + pd.Timedelta(hours=5), "W001", "P001", f"S{index:06d}C"),
            ("received", base + pd.Timedelta(hours=6), "P001", "W001", f"S{index:06d}C"),
            ("dispensed", base + pd.Timedelta(hours=8), "P001", "", ""),
        ]
        for event_type, timestamp, node_id, related_node_id, shipment_id in journey:
            event_rows.append(
                {
                    "event_id": f"EV{event_id:08d}",
                    "batch_id": batch_id,
                    "event_type": event_type,
                    "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "node_id": node_id,
                    "related_node_id": related_node_id,
                    "shipment_id": shipment_id,
                    "scan_count": 1,
                    "temperature_c": 22.0,
                    "notes": "Normal custody event",
                }
            )
            event_id += 1
    events = pd.DataFrame(event_rows)
    violations = pd.DataFrame(
        [
            {
                "violation_id": "V000001",
                "batch_id": "B000001",
                "node_id": "D001",
                "rule_name": "duplicate_serial_scan",
                "severity": "high",
                "event_id": "EV00000003",
                "related_event_id": "EV00000004",
                "details": "Same serialization observed at D001 and W001 within 10 minutes.",
            }
        ]
    )
    labels_nodes = pd.DataFrame(
        [
            {"node_id": "D001", "node_risk_label": 0, "risk_categories": ""},
            {"node_id": "M001", "node_risk_label": 0, "risk_categories": ""},
            {"node_id": "P001", "node_risk_label": 0, "risk_categories": ""},
            {"node_id": "W001", "node_risk_label": 1, "risk_categories": "source_candidate"},
        ]
    )
    labels_batches = pd.DataFrame(
        [
            {
                "batch_id": batch_id,
                "batch_authenticity": "counterfeit" if index <= 5 else "genuine",
                "true_source_node_id": "W001" if index <= 5 else "",
                "attack_types": "source_injection" if index <= 5 else "",
                "inspection_priority": 1 if index <= 5 else 0,
            }
            for index, batch_id in enumerate(batches["batch_id"], start=1)
        ]
    )
    labels_edges = pd.DataFrame(
        [
            {
                "edge_id": "E000001",
                "source": "M001",
                "target": "D001",
                "edge_risk_label": 0,
                "attack_types": "",
            },
            {
                "edge_id": "E000002",
                "source": "D001",
                "target": "W001",
                "edge_risk_label": 1,
                "attack_types": "collusion",
            },
            {
                "edge_id": "E000003",
                "source": "W001",
                "target": "P001",
                "edge_risk_label": 0,
                "attack_types": "",
            },
        ]
    )
    splits = create_batch_splits(labels_batches, config)
    data, entity_index, metadata = build_graph(
        nodes,
        supply_edges,
        batches,
        events,
        violations,
        labels_nodes,
        labels_batches,
        labels_edges,
        splits,
        config,
    )
    batch_features = build_batch_features(
        batches,
        events,
        nodes,
        supply_edges,
        violations,
        config,
    )
    return {
        "config": config,
        "nodes": nodes,
        "supply_edges": supply_edges,
        "batches": batches,
        "events": events,
        "labels_nodes": labels_nodes,
        "labels_batches": labels_batches,
        "labels_edges": labels_edges,
        "splits": splits,
        "data": data,
        "entity_index": entity_index,
        "metadata": metadata,
        "batch_features": batch_features,
    }


def test_entity_index_contains_every_entity_once_and_actor_order(
    graph_fixture: dict[str, Any],
) -> None:
    entity_index = graph_fixture["entity_index"]
    nodes = graph_fixture["nodes"]
    batches = graph_fixture["batches"]

    assert len(entity_index) == len(nodes) + len(batches)
    assert entity_index["graph_index"].is_unique
    assert list(entity_index["graph_index"]) == list(range(len(entity_index)))
    assert entity_index["entity_id"].is_unique
    assert set(entity_index["entity_id"]) == set(nodes["node_id"]) | set(batches["batch_id"])
    assert list(entity_index.head(len(nodes))["entity_type"]) == sorted(nodes["role"])
    assert (entity_index.tail(len(batches))["entity_type"] == "batch").all()


def test_graph_node_features_and_masks_are_valid(graph_fixture: dict[str, Any]) -> None:
    data = graph_fixture["data"]
    entity_count = len(graph_fixture["entity_index"])

    assert data.num_nodes == entity_count
    assert data.x.shape[0] == entity_count
    assert data.x.dtype == torch.float32
    assert not torch.isnan(data.x).any()
    assert torch.isfinite(data.x).all()
    assert not torch.logical_and(data.actor_mask, data.batch_mask).any()
    assert torch.logical_or(data.actor_mask, data.batch_mask).all()


def test_graph_edges_are_valid_and_deduplicated(graph_fixture: dict[str, Any]) -> None:
    data = graph_fixture["data"]
    entity_index = graph_fixture["entity_index"]
    supply_edges = graph_fixture["supply_edges"]
    entity_to_index = entity_index.set_index("entity_id")["graph_index"].to_dict()
    edge_pairs = set(map(tuple, data.edge_index.t().tolist()))

    assert data.edge_index.shape[0] == 2
    assert data.edge_index.shape[1] == len(data.edge_type)
    assert data.edge_index.min() >= 0
    assert data.edge_index.max() < data.num_nodes
    assert not (data.edge_index[0] == data.edge_index[1]).any()
    for edge in supply_edges.to_dict("records"):
        forward = (entity_to_index[edge["source"]], entity_to_index[edge["target"]])
        reverse = (entity_to_index[edge["target"]], entity_to_index[edge["source"]])
        assert forward in edge_pairs
        assert reverse in edge_pairs

    batch_actor_edge_count = int(
        (data.edge_type == EDGE_TYPE_MAPPING["batch_to_actor"]).sum()
    )
    assert batch_actor_edge_count == len(graph_fixture["batches"]) * 4
    assert len(edge_pairs) == data.edge_index.shape[1]


def test_targets_and_edge_labels_are_kept_out_of_features(
    graph_fixture: dict[str, Any],
) -> None:
    data = graph_fixture["data"]
    labels_batches = graph_fixture["labels_batches"]
    labels_nodes = graph_fixture["labels_nodes"]

    assert (data.batch_y[data.actor_mask] == -1).all()
    assert (data.actor_y[data.batch_mask] == -1).all()
    assert int((data.batch_y == 1).sum()) == int(
        (labels_batches["batch_authenticity"] == "counterfeit").sum()
    )
    assert int((data.actor_y == 1).sum()) == int(labels_nodes["node_risk_label"].sum())
    assert "edge_risk_label" not in data.edge_feature_names
    assert int((data.edge_y == 1).sum()) == 2


def test_train_val_test_masks_are_batch_only_exclusive_and_stratified(
    graph_fixture: dict[str, Any],
) -> None:
    data = graph_fixture["data"]
    splits = graph_fixture["splits"]
    labels = graph_fixture["labels_batches"].set_index("batch_id")["batch_authenticity"]

    for mask in [data.train_mask, data.val_mask, data.test_mask]:
        assert not mask[data.actor_mask].any()
    assert not torch.logical_and(data.train_mask, data.val_mask).any()
    assert not torch.logical_and(data.train_mask, data.test_mask).any()
    assert not torch.logical_and(data.val_mask, data.test_mask).any()
    assert torch.equal(
        torch.logical_or(torch.logical_or(data.train_mask, data.val_mask), data.test_mask),
        data.batch_mask,
    )
    assert splits["split"].value_counts().to_dict() == {"train": 6, "val": 2, "test": 2}
    for split_name, split_batch_ids in splits.groupby("split")["batch_id"]:
        split_labels = labels.loc[split_batch_ids]
        assert set(split_labels) == {"genuine", "counterfeit"}


def test_same_seed_creates_identical_splits(graph_fixture: dict[str, Any]) -> None:
    first = create_batch_splits(
        graph_fixture["labels_batches"],
        graph_fixture["config"],
    )
    second = create_batch_splits(
        graph_fixture["labels_batches"],
        graph_fixture["config"],
    )

    pd.testing.assert_frame_equal(first, second)


def test_batch_features_are_numeric_fair_and_one_row_per_batch(
    graph_fixture: dict[str, Any],
) -> None:
    batch_features = graph_fixture["batch_features"]
    batches = graph_fixture["batches"]
    banned_columns = {
        "batch_authenticity",
        "true_source_node_id",
        "inspection_priority",
        "attack_types",
        "node_risk_label",
        "edge_risk_label",
        "risk_categories",
    }
    forbidden_global = ["pagerank", "betweenness", "centrality", "community", "shortest", "two_hop"]

    assert len(batch_features) == len(batches)
    assert batch_features["batch_id"].is_unique
    assert all(
        pd.api.types.is_numeric_dtype(batch_features[column])
        for column in batch_features.columns
        if column != "batch_id"
    )
    assert banned_columns.isdisjoint(batch_features.columns)
    assert RAW_ID_FEATURE_NAMES.isdisjoint(batch_features.columns)
    assert "serialization_group_size" in batch_features.columns
    assert "serialization_id" not in batch_features.columns
    assert "unique_one_hop_neighbor_count" in batch_features.columns
    assert "mean_one_hop_neighbor_reputation" in batch_features.columns
    assert not any(
        any(fragment in column for fragment in forbidden_global)
        for column in batch_features.columns
    )


def test_builder_functions_do_not_require_attack_manifest(graph_fixture: dict[str, Any]) -> None:
    assert graph_fixture["data"].num_nodes == len(graph_fixture["entity_index"])
    assert "attack_manifest" not in graph_fixture["metadata"]["input_file_paths"]


@pytest.mark.parametrize("bad_column", ["batch_authenticity", "true_source_node_id"])
def test_validate_no_label_leakage_rejects_bad_feature_names(bad_column: str) -> None:
    bad_features = pd.DataFrame({"batch_id": ["B000001"], bad_column: [1]})

    with pytest.raises(ValueError):
        validate_no_label_leakage(bad_features, [], [])
