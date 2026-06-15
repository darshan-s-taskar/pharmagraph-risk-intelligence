"""Synthetic pharmaceutical supply-chain topology generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROLE_SPECS = (
    ("manufacturer", "M", "num_manufacturers"),
    ("distributor", "D", "num_distributors"),
    ("warehouse", "W", "num_warehouses"),
    ("pharmacy", "P", "num_pharmacies"),
)

ALLOWED_ROLE_FLOWS = (
    ("manufacturer", "distributor"),
    ("manufacturer", "warehouse"),
    ("distributor", "warehouse"),
    ("distributor", "pharmacy"),
    ("warehouse", "pharmacy"),
)


def _rng(config: dict[str, Any], offset: int = 0) -> np.random.Generator:
    seed = int(config["project"]["seed"])
    return np.random.default_rng(seed + offset)


def generate_nodes(config: dict[str, Any]) -> pd.DataFrame:
    """Generate synthetic supply-chain entity nodes."""
    generator_config = config["generator"]
    rng = _rng(config)

    regions = list(generator_config["regions"])
    license_probabilities = generator_config["license_status_probabilities"]
    license_statuses = list(license_probabilities.keys())
    license_weights = np.array(list(license_probabilities.values()), dtype=float)
    license_weights = license_weights / license_weights.sum()

    years_active_config = generator_config["years_active"]
    violation_config = generator_config["past_violation_count"]
    reputation_config = generator_config["reputation_score"]

    rows: list[dict[str, Any]] = []
    for role, prefix, count_key in ROLE_SPECS:
        count = int(generator_config[count_key])
        for index in range(1, count + 1):
            rows.append(
                {
                    "node_id": f"{prefix}{index:03d}",
                    "role": role,
                    "region": rng.choice(regions),
                    "license_status": rng.choice(
                        license_statuses,
                        p=license_weights,
                    ),
                    "years_active": int(
                        rng.integers(
                            int(years_active_config["min"]),
                            int(years_active_config["max"]) + 1,
                        )
                    ),
                    "past_violation_count": int(
                        min(
                            rng.poisson(float(violation_config["lambda"])),
                            int(violation_config["max"]),
                        )
                    ),
                    "reputation_score": round(
                        float(
                            rng.beta(
                                float(reputation_config["alpha"]),
                                float(reputation_config["beta"]),
                            )
                        ),
                        int(reputation_config["decimals"]),
                    ),
                }
            )

    return pd.DataFrame(rows)


def generate_supply_edges(nodes: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Generate directed supply-chain edges between valid role tiers."""
    generator_config = config["generator"]
    rng = _rng(config, offset=1)

    nodes_by_role = {
        role: nodes.loc[nodes["role"] == role, "node_id"].tolist()
        for role, _, _ in ROLE_SPECS
    }
    node_roles = nodes.set_index("node_id")["role"].to_dict()

    for role, node_ids in nodes_by_role.items():
        if not node_ids:
            raise ValueError(f"Cannot generate edges without {role} nodes.")

    edge_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def add_edge(source: str, target: str) -> None:
        pair = (source, target)
        if source != target and pair not in seen_pairs:
            seen_pairs.add(pair)
            edge_pairs.append(pair)

    for distributor in nodes_by_role["distributor"]:
        add_edge(str(rng.choice(nodes_by_role["manufacturer"])), distributor)

    for warehouse in nodes_by_role["warehouse"]:
        add_edge(str(rng.choice(nodes_by_role["distributor"])), warehouse)

    for pharmacy in nodes_by_role["pharmacy"]:
        add_edge(str(rng.choice(nodes_by_role["warehouse"])), pharmacy)

    connection_density = float(generator_config["connection_density"])
    for source_role, target_role in ALLOWED_ROLE_FLOWS:
        for source in nodes_by_role[source_role]:
            for target in nodes_by_role[target_role]:
                if rng.random() < connection_density:
                    add_edge(source, target)

    distance_config = generator_config["edge_distance_km"]
    delay_config = generator_config["expected_delay_hours"]
    transport_modes = list(generator_config["transport_modes"])

    rows: list[dict[str, Any]] = []
    for index, (source, target) in enumerate(edge_pairs, start=1):
        source_role = node_roles[source]
        target_role = node_roles[target]
        rows.append(
            {
                "edge_id": f"E{index:06d}",
                "source": source,
                "target": target,
                "source_role": source_role,
                "target_role": target_role,
                "distance_km": round(
                    float(
                        rng.uniform(
                            float(distance_config["min"]),
                            float(distance_config["max"]),
                        )
                    ),
                    2,
                ),
                "expected_delay_hours": round(
                    float(
                        rng.uniform(
                            float(delay_config["min"]),
                            float(delay_config["max"]),
                        )
                    ),
                    2,
                ),
                "transport_mode": rng.choice(transport_modes),
            }
        )

    return pd.DataFrame(rows)


def generate_topology(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate nodes and directed supply-chain edges."""
    nodes_df = generate_nodes(config)
    edges_df = generate_supply_edges(nodes_df, config)
    return nodes_df, edges_df


def save_topology(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    """Save topology CSV files to the configured data directory."""
    data_dir = Path(config["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    nodes_df.to_csv(data_dir / "nodes.csv", index=False)
    edges_df.to_csv(data_dir / "supply_edges.csv", index=False)
