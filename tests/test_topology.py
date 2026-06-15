"""Tests for synthetic topology generation."""

from src.config import load_config
from src.generator.topology import generate_nodes, generate_supply_edges


REQUIRED_NODE_COLUMNS = {
    "node_id",
    "role",
    "region",
    "license_status",
    "years_active",
    "past_violation_count",
    "reputation_score",
}

VALID_DIRECTIONS = {
    ("manufacturer", "distributor"),
    ("manufacturer", "warehouse"),
    ("distributor", "warehouse"),
    ("distributor", "pharmacy"),
    ("warehouse", "pharmacy"),
}

LEAKAGE_COLUMNS = {
    "node_risk_label",
    "edge_risk_label",
    "batch_authenticity",
    "true_source_node_id",
    "compromised",
    "is_counterfeit",
}


def test_generate_nodes_exact_count_unique_ids_and_required_columns() -> None:
    config = load_config()
    nodes = generate_nodes(config)
    generator_config = config["generator"]
    expected_count = (
        generator_config["num_manufacturers"]
        + generator_config["num_distributors"]
        + generator_config["num_warehouses"]
        + generator_config["num_pharmacies"]
    )

    assert len(nodes) == expected_count
    assert nodes["node_id"].is_unique
    assert REQUIRED_NODE_COLUMNS.issubset(nodes.columns)


def test_generate_supply_edges_are_valid_and_cover_all_downstream_nodes() -> None:
    config = load_config()
    nodes = generate_nodes(config)
    edges = generate_supply_edges(nodes, config)
    node_ids = set(nodes["node_id"])

    assert not (edges["source"] == edges["target"]).any()
    assert set(edges["source"]).issubset(node_ids)
    assert set(edges["target"]).issubset(node_ids)
    assert set(zip(edges["source_role"], edges["target_role"])).issubset(
        VALID_DIRECTIONS
    )

    distributors = set(nodes.loc[nodes["role"] == "distributor", "node_id"])
    warehouses = set(nodes.loc[nodes["role"] == "warehouse", "node_id"])
    pharmacies = set(nodes.loc[nodes["role"] == "pharmacy", "node_id"])

    distributor_targets = set(
        edges.loc[
            (edges["source_role"] == "manufacturer")
            & (edges["target_role"] == "distributor"),
            "target",
        ]
    )
    warehouse_targets = set(
        edges.loc[
            (edges["source_role"] == "distributor")
            & (edges["target_role"] == "warehouse"),
            "target",
        ]
    )
    pharmacy_targets = set(
        edges.loc[
            (edges["source_role"] == "warehouse")
            & (edges["target_role"] == "pharmacy"),
            "target",
        ]
    )

    assert distributors.issubset(distributor_targets)
    assert warehouses.issubset(warehouse_targets)
    assert pharmacies.issubset(pharmacy_targets)


def test_topology_has_no_label_leakage_columns() -> None:
    config = load_config()
    nodes = generate_nodes(config)
    edges = generate_supply_edges(nodes, config)

    assert LEAKAGE_COLUMNS.isdisjoint(nodes.columns)
    assert LEAKAGE_COLUMNS.isdisjoint(edges.columns)
