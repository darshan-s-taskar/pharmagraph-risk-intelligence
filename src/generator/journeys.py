"""Synthetic normal batch journey and custody event generation."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


NORMAL_EVENT_NOTE = "Normal custody event"


def _rng(config: dict[str, Any], offset: int = 20) -> np.random.Generator:
    seed = int(config["project"]["seed"])
    return np.random.default_rng(seed + offset)


def _random_hours(
    rng: np.random.Generator,
    bounds: dict[str, Any],
) -> pd.Timedelta:
    return pd.Timedelta(
        hours=float(rng.uniform(float(bounds["min"]), float(bounds["max"])))
    )


def _temperature(
    rng: np.random.Generator,
    config: dict[str, Any],
    transport_mode: str | None = None,
) -> float:
    temperature_config = config["generator"]["journey"]["temperature_c"]
    range_key = "cold_chain" if transport_mode == "cold_chain" else "ambient"
    bounds = temperature_config[range_key]
    return round(float(rng.uniform(float(bounds["min"]), float(bounds["max"]))), 2)


def generate_batches(nodes_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Generate genuine medicine batches without labels."""
    generator_config = config["generator"]
    journey_config = generator_config["journey"]
    quantity_config = generator_config["batch_quantity"]
    expiry_config = journey_config["expiry_months"]
    rng = _rng(config)

    manufacturers = nodes_df.loc[
        nodes_df["role"] == "manufacturer",
        "node_id",
    ].tolist()
    if not manufacturers:
        raise ValueError("Cannot generate batches without manufacturer nodes.")

    drug_catalog = list(generator_config["drug_catalog"])
    if not drug_catalog:
        raise ValueError("generator.drug_catalog must contain at least one drug.")

    start_date = pd.Timestamp(journey_config["start_date"])
    max_start_day_offset = int(journey_config["max_start_day_offset"])

    rows: list[dict[str, Any]] = []
    for index in range(1, int(generator_config["num_batches"]) + 1):
        drug_index = int(rng.integers(0, len(drug_catalog)))
        manufacturing_date = start_date + pd.Timedelta(
            days=int(rng.integers(0, max_start_day_offset + 1))
        )
        expiry_date = manufacturing_date + pd.DateOffset(
            months=int(
                rng.integers(int(expiry_config["min"]), int(expiry_config["max"]) + 1)
            )
        )

        rows.append(
            {
                "batch_id": f"B{index:06d}",
                "drug_id": f"DRUG{drug_index + 1:03d}",
                "drug_name": drug_catalog[drug_index],
                "quantity": int(
                    rng.integers(
                        int(quantity_config["min"]),
                        int(quantity_config["max"]) + 1,
                    )
                ),
                "manufacturing_date": manufacturing_date.strftime("%Y-%m-%d"),
                "expiry_date": expiry_date.strftime("%Y-%m-%d"),
                "serialization_id": f"SER{index:08d}",
                "declared_manufacturer": str(rng.choice(manufacturers)),
            }
        )

    return pd.DataFrame(rows)


def _build_adjacency(
    edges_df: pd.DataFrame,
) -> tuple[
    dict[tuple[str, str], list[str]],
    dict[tuple[str, str], dict[str, Any]],
]:
    adjacency: dict[tuple[str, str], list[str]] = defaultdict(list)
    edge_lookup: dict[tuple[str, str], dict[str, Any]] = {}

    for edge in edges_df.to_dict("records"):
        source = str(edge["source"])
        target = str(edge["target"])
        adjacency[(source, str(edge["target_role"]))].append(target)
        edge_lookup[(source, target)] = edge

    return adjacency, edge_lookup


def _shuffled(
    values: list[str],
    rng: np.random.Generator,
) -> list[str]:
    shuffled = list(values)
    rng.shuffle(shuffled)
    return shuffled


def _choose_standard_path(
    manufacturer: str,
    adjacency: dict[tuple[str, str], list[str]],
    rng: np.random.Generator,
) -> list[str] | None:
    for distributor in _shuffled(adjacency.get((manufacturer, "distributor"), []), rng):
        warehouses = [
            warehouse
            for warehouse in adjacency.get((distributor, "warehouse"), [])
            if adjacency.get((warehouse, "pharmacy"), [])
        ]
        if warehouses:
            warehouse = str(rng.choice(warehouses))
            pharmacy = str(rng.choice(adjacency[(warehouse, "pharmacy")]))
            return [manufacturer, distributor, warehouse, pharmacy]
    return None


def _choose_manufacturer_warehouse_path(
    manufacturer: str,
    adjacency: dict[tuple[str, str], list[str]],
    rng: np.random.Generator,
) -> list[str] | None:
    warehouses = [
        warehouse
        for warehouse in adjacency.get((manufacturer, "warehouse"), [])
        if adjacency.get((warehouse, "pharmacy"), [])
    ]
    if not warehouses:
        return None
    warehouse = str(rng.choice(warehouses))
    pharmacy = str(rng.choice(adjacency[(warehouse, "pharmacy")]))
    return [manufacturer, warehouse, pharmacy]


def _choose_distributor_pharmacy_path(
    manufacturer: str,
    adjacency: dict[tuple[str, str], list[str]],
    rng: np.random.Generator,
) -> list[str] | None:
    distributors = [
        distributor
        for distributor in adjacency.get((manufacturer, "distributor"), [])
        if adjacency.get((distributor, "pharmacy"), [])
    ]
    if not distributors:
        return None
    distributor = str(rng.choice(distributors))
    pharmacy = str(rng.choice(adjacency[(distributor, "pharmacy")]))
    return [manufacturer, distributor, pharmacy]


def _choose_path(
    manufacturer: str,
    adjacency: dict[tuple[str, str], list[str]],
    config: dict[str, Any],
    rng: np.random.Generator,
) -> list[str]:
    journey_config = config["generator"]["journey"]
    min_hops = int(journey_config["min_hops"])
    max_hops = int(journey_config["max_hops"])

    candidates = [
        _choose_standard_path(manufacturer, adjacency, rng),
        _choose_manufacturer_warehouse_path(manufacturer, adjacency, rng),
        _choose_distributor_pharmacy_path(manufacturer, adjacency, rng),
    ]
    available_paths = [path for path in candidates if path is not None]
    preferred_paths = [
        path for path in available_paths if min_hops <= len(path) - 1 <= max_hops
    ]

    if preferred_paths:
        return list(preferred_paths[int(rng.integers(0, len(preferred_paths)))])
    if available_paths:
        return list(available_paths[int(rng.integers(0, len(available_paths)))])

    raise ValueError(f"No valid path from manufacturer {manufacturer} to a pharmacy.")


def generate_events(
    batches_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Generate normal custody events for genuine batch journeys."""
    journey_config = config["generator"]["journey"]
    rng = _rng(config, offset=21)
    adjacency, edge_lookup = _build_adjacency(edges_df)
    node_ids = set(nodes_df["node_id"])

    event_counter = 1
    shipment_counter = 1
    rows: list[dict[str, Any]] = []

    def add_event(
        event_type: str,
        timestamp: pd.Timestamp,
        batch_id: str,
        node_id: str,
        related_node_id: str,
        shipment_id: str,
        transport_mode: str | None = None,
    ) -> None:
        nonlocal event_counter
        if node_id not in node_ids:
            raise ValueError(f"Unknown event node_id: {node_id}")
        rows.append(
            {
                "event_id": f"EV{event_counter:08d}",
                "batch_id": batch_id,
                "event_type": event_type,
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "node_id": node_id,
                "related_node_id": related_node_id,
                "shipment_id": shipment_id,
                "scan_count": int(journey_config["scan_count"]),
                "temperature_c": _temperature(rng, config, transport_mode),
                "notes": NORMAL_EVENT_NOTE,
            }
        )
        event_counter += 1

    for batch in batches_df.to_dict("records"):
        batch_id = str(batch["batch_id"])
        manufacturer = str(batch["declared_manufacturer"])
        path = _choose_path(manufacturer, adjacency, config, rng)
        timestamp = pd.Timestamp(batch["manufacturing_date"])

        add_event(
            event_type="manufactured",
            timestamp=timestamp,
            batch_id=batch_id,
            node_id=manufacturer,
            related_node_id="",
            shipment_id="",
        )

        for source, target in zip(path[:-1], path[1:]):
            edge = edge_lookup[(source, target)]
            transport_mode = str(edge["transport_mode"])
            shipment_id = f"S{shipment_counter:08d}"
            shipment_counter += 1

            timestamp += _random_hours(rng, journey_config["dispatch_delay_hours"])
            add_event(
                event_type="dispatched",
                timestamp=timestamp,
                batch_id=batch_id,
                node_id=source,
                related_node_id=target,
                shipment_id=shipment_id,
                transport_mode=transport_mode,
            )

            timestamp += pd.Timedelta(hours=float(edge["expected_delay_hours"]))
            add_event(
                event_type="received",
                timestamp=timestamp,
                batch_id=batch_id,
                node_id=target,
                related_node_id=source,
                shipment_id=shipment_id,
                transport_mode=transport_mode,
            )

            if rng.random() < float(journey_config["inspection_probability"]):
                timestamp += _random_hours(rng, journey_config["inspection_delay_hours"])
                add_event(
                    event_type="inspected",
                    timestamp=timestamp,
                    batch_id=batch_id,
                    node_id=target,
                    related_node_id="",
                    shipment_id=shipment_id,
                    transport_mode=transport_mode,
                )

            timestamp += _random_hours(rng, journey_config["handling_delay_hours"])

        timestamp += _random_hours(rng, journey_config["dispense_delay_hours"])
        add_event(
            event_type="dispensed",
            timestamp=timestamp,
            batch_id=batch_id,
            node_id=path[-1],
            related_node_id="",
            shipment_id="",
        )

    return pd.DataFrame(rows)


def generate_journeys(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load topology CSVs and generate batches plus normal events."""
    data_dir = Path(config["paths"]["data_dir"])
    nodes_df = pd.read_csv(data_dir / "nodes.csv")
    edges_df = pd.read_csv(data_dir / "supply_edges.csv")
    batches_df = generate_batches(nodes_df, config)
    events_df = generate_events(batches_df, nodes_df, edges_df, config)
    return batches_df, events_df


def save_journeys(
    batches_df: pd.DataFrame,
    events_df: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    """Save synthetic batch and event CSV files."""
    data_dir = Path(config["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    batches_df.to_csv(data_dir / "batches.csv", index=False)
    events_df.to_csv(data_dir / "events.csv", index=False)
