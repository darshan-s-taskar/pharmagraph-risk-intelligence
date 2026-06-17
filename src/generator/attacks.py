"""Configurable integrity attack injection and ground-truth labeling."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.generator.journeys import NORMAL_EVENT_NOTE


LEAKAGE_COLUMNS = {
    "node_risk_label",
    "edge_risk_label",
    "batch_authenticity",
    "true_source_node_id",
    "inspection_priority",
    "compromised",
    "is_counterfeit",
    "attack_type",
    "fraud",
    "risk_label",
}

EVENT_COLUMNS = [
    "event_id",
    "batch_id",
    "event_type",
    "timestamp",
    "node_id",
    "related_node_id",
    "shipment_id",
    "scan_count",
    "temperature_c",
    "notes",
]


def _rng(config: dict[str, Any]) -> np.random.Generator:
    return np.random.default_rng(int(config["project"]["seed"]) + 100)


def _rate_count(total: int, rate: float) -> int:
    if total <= 0 or rate <= 0:
        return 0
    return min(total, max(1, int(math.floor((total * rate) + 0.5))))


def _sample(values: list[str], count: int, rng: np.random.Generator) -> list[str]:
    if count <= 0 or not values:
        return []
    ordered = sorted(values)
    size = min(count, len(ordered))
    return [str(value) for value in rng.choice(ordered, size=size, replace=False)]


def _build_edge_maps(
    edges_df: pd.DataFrame,
) -> tuple[dict[str, list[str]], dict[tuple[str, str], dict[str, Any]]]:
    adjacency: dict[str, list[str]] = defaultdict(list)
    edge_lookup: dict[tuple[str, str], dict[str, Any]] = {}

    for edge in edges_df.to_dict("records"):
        source = str(edge["source"])
        target = str(edge["target"])
        adjacency[source].append(target)
        edge_lookup[(source, target)] = edge

    return adjacency, edge_lookup


def _candidate_paths_to_pharmacy(
    source: str,
    node_roles: dict[str, str],
    adjacency: dict[str, list[str]],
) -> list[list[str]]:
    source_role = node_roles[source]
    paths: list[list[str]] = []

    if source_role == "distributor":
        for target in adjacency.get(source, []):
            target_role = node_roles[target]
            if target_role == "pharmacy":
                paths.append([source, target])
            elif target_role == "warehouse":
                for pharmacy in adjacency.get(target, []):
                    if node_roles[pharmacy] == "pharmacy":
                        paths.append([source, target, pharmacy])
    elif source_role == "warehouse":
        for target in adjacency.get(source, []):
            if node_roles[target] == "pharmacy":
                paths.append([source, target])

    return paths


def _choose_path(
    source: str,
    node_roles: dict[str, str],
    adjacency: dict[str, list[str]],
    rng: np.random.Generator,
    exclude_path: list[str] | None = None,
    required_prefix: tuple[str, str] | None = None,
) -> list[str] | None:
    paths = _candidate_paths_to_pharmacy(source, node_roles, adjacency)
    if required_prefix is not None:
        paths = [path for path in paths if path[:2] == list(required_prefix)]
    if exclude_path is not None:
        paths = [path for path in paths if path != exclude_path]
    if not paths:
        return None
    return list(paths[int(rng.integers(0, len(paths)))])


def _path_edge_ids(
    path: list[str],
    edge_lookup: dict[tuple[str, str], dict[str, Any]],
) -> list[str]:
    return [
        str(edge_lookup[(source, target)]["edge_id"])
        for source, target in zip(path[:-1], path[1:])
    ]


def _event_temperature(
    config: dict[str, Any],
    rng: np.random.Generator,
    transport_mode: str | None = None,
) -> float:
    temperature_config = config["generator"]["journey"]["temperature_c"]
    key = "cold_chain" if transport_mode == "cold_chain" else "ambient"
    bounds = temperature_config[key]
    return round(float(rng.uniform(float(bounds["min"]), float(bounds["max"]))), 2)


def _random_hours(
    rng: np.random.Generator,
    bounds: dict[str, Any],
) -> pd.Timedelta:
    return pd.Timedelta(
        hours=float(rng.uniform(float(bounds["min"]), float(bounds["max"])))
    )


def _next_shipment_number(events_df: pd.DataFrame) -> int:
    highest = 0
    for value in events_df.get("shipment_id", pd.Series(dtype=str)).dropna():
        match = re.fullmatch(r"S(\d+)", str(value))
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def _make_event(
    batch_id: str,
    event_type: str,
    timestamp: pd.Timestamp,
    node_id: str,
    related_node_id: str,
    shipment_id: str,
    config: dict[str, Any],
    rng: np.random.Generator,
    transport_mode: str | None = None,
    note: str = NORMAL_EVENT_NOTE,
) -> dict[str, Any]:
    return {
        "event_id": "TMP",
        "batch_id": batch_id,
        "event_type": event_type,
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "node_id": node_id,
        "related_node_id": related_node_id,
        "shipment_id": shipment_id,
        "scan_count": int(config["generator"]["journey"]["scan_count"]),
        "temperature_c": _event_temperature(config, rng, transport_mode),
        "notes": note,
    }


def _rebuild_events_from_source(
    batch_id: str,
    source: str,
    path: list[str],
    start_time: pd.Timestamp,
    edge_lookup: dict[tuple[str, str], dict[str, Any]],
    config: dict[str, Any],
    rng: np.random.Generator,
    shipment_number: int,
) -> tuple[list[dict[str, Any]], int]:
    journey_config = config["generator"]["journey"]
    timestamp = start_time
    rows = [
        _make_event(
            batch_id=batch_id,
            event_type="received",
            timestamp=timestamp,
            node_id=source,
            related_node_id="",
            shipment_id="",
            config=config,
            rng=rng,
        )
    ]

    for source_node, target_node in zip(path[:-1], path[1:]):
        edge = edge_lookup[(source_node, target_node)]
        transport_mode = str(edge["transport_mode"])
        shipment_id = f"S{shipment_number:08d}"
        shipment_number += 1

        timestamp += _random_hours(rng, journey_config["dispatch_delay_hours"])
        rows.append(
            _make_event(
                batch_id=batch_id,
                event_type="dispatched",
                timestamp=timestamp,
                node_id=source_node,
                related_node_id=target_node,
                shipment_id=shipment_id,
                config=config,
                rng=rng,
                transport_mode=transport_mode,
            )
        )

        timestamp += pd.Timedelta(hours=float(edge["expected_delay_hours"]))
        rows.append(
            _make_event(
                batch_id=batch_id,
                event_type="received",
                timestamp=timestamp,
                node_id=target_node,
                related_node_id=source_node,
                shipment_id=shipment_id,
                config=config,
                rng=rng,
                transport_mode=transport_mode,
            )
        )

        timestamp += _random_hours(rng, journey_config["handling_delay_hours"])

    timestamp += _random_hours(rng, journey_config["dispense_delay_hours"])
    rows.append(
        _make_event(
            batch_id=batch_id,
            event_type="dispensed",
            timestamp=timestamp,
            node_id=path[-1],
            related_node_id="",
            shipment_id="",
            config=config,
            rng=rng,
        )
    )

    return rows, shipment_number


def _event_start_time(events_df: pd.DataFrame, batch_id: str) -> pd.Timestamp:
    batch_events = events_df.loc[events_df["batch_id"] == batch_id]
    if batch_events.empty:
        return pd.Timestamp("2025-01-01")
    return pd.to_datetime(batch_events["timestamp"]).min()


def _add_manifest(
    rows: list[dict[str, Any]],
    attack_type: str,
    batch_id: str = "",
    source_node_id: str = "",
    affected_node_id: str = "",
    source: str = "",
    target: str = "",
    details: dict[str, Any] | None = None,
) -> None:
    rows.append(
        {
            "attack_id": f"A{len(rows) + 1:06d}",
            "attack_type": attack_type,
            "batch_id": batch_id,
            "source_node_id": source_node_id,
            "affected_node_id": affected_node_id,
            "source": source,
            "target": target,
            "details": json.dumps(details or {}, sort_keys=True),
        }
    )


def _add_category(
    categories: dict[str, set[str]],
    key: str,
    category: str,
) -> None:
    categories[key].add(category)


def _find_collusion_pair(
    edges_df: pd.DataFrame,
    node_roles: dict[str, str],
    adjacency: dict[str, list[str]],
    rng: np.random.Generator,
) -> tuple[str, str] | None:
    pairs: list[tuple[str, str]] = []
    distributor_warehouse_edges = edges_df.loc[
        (edges_df["source_role"] == "distributor")
        & (edges_df["target_role"] == "warehouse")
    ]
    for edge in distributor_warehouse_edges.to_dict("records"):
        source = str(edge["source"])
        target = str(edge["target"])
        if _choose_path(
            source,
            node_roles,
            adjacency,
            rng,
            required_prefix=(source, target),
        ):
            pairs.append((source, target))
    if not pairs:
        return None
    return pairs[int(rng.integers(0, len(pairs)))]


def _select_compromised_nodes(
    nodes_df: pd.DataFrame,
    config: dict[str, Any],
    rng: np.random.Generator,
    required_nodes: set[str],
    node_roles: dict[str, str],
    adjacency: dict[str, list[str]],
) -> set[str]:
    eligible = nodes_df.loc[
        nodes_df["role"].isin(["distributor", "warehouse"]),
        "node_id",
    ].tolist()
    path_capable = [
        node_id
        for node_id in eligible
        if _candidate_paths_to_pharmacy(node_id, node_roles, adjacency)
    ]
    count = _rate_count(
        len(eligible),
        float(config["attacks"]["compromised_node_rate"]),
    )
    selected = set(required_nodes)
    fill_candidates = [node_id for node_id in path_capable if node_id not in selected]
    selected.update(_sample(fill_candidates, max(0, count - len(selected)), rng))
    if not selected and path_capable and count > 0:
        selected.add(str(rng.choice(sorted(path_capable))))
    return selected


def _choose_clone_serial(
    batches_df: pd.DataFrame,
    counterfeit_batch_id: str,
    counterfeit_batch_ids: set[str],
    rng: np.random.Generator,
) -> str:
    genuine_candidates = batches_df.loc[
        ~batches_df["batch_id"].isin(counterfeit_batch_ids),
        ["batch_id", "serialization_id"],
    ]
    candidates = genuine_candidates
    if candidates.empty:
        candidates = batches_df.loc[
            batches_df["batch_id"] != counterfeit_batch_id,
            ["batch_id", "serialization_id"],
        ]
    chosen = candidates.iloc[int(rng.integers(0, len(candidates)))]
    return str(chosen["serialization_id"])


def _replace_batch_events(
    events_df: pd.DataFrame,
    batch_id: str,
    new_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    remaining = events_df.loc[events_df["batch_id"] != batch_id]
    return pd.concat([remaining, pd.DataFrame(new_rows)], ignore_index=True)


def _choose_alternate_path(
    source: str,
    current_path: list[str],
    node_roles: dict[str, str],
    adjacency: dict[str, list[str]],
    rng: np.random.Generator,
    required_prefix: tuple[str, str] | None = None,
) -> list[str] | None:
    return _choose_path(
        source,
        node_roles,
        adjacency,
        rng,
        exclude_path=current_path,
        required_prefix=required_prefix,
    )


def _add_neutral_scan_event(
    events_df: pd.DataFrame,
    batch_id: str,
    nodes_df: pd.DataFrame,
    config: dict[str, Any],
    rng: np.random.Generator,
    minutes_window: int,
    same_region: bool,
) -> pd.DataFrame:
    batch_events = events_df.loc[events_df["batch_id"] == batch_id].copy()
    batch_events["timestamp"] = pd.to_datetime(batch_events["timestamp"])
    reference_candidates = batch_events.loc[batch_events["event_type"] != "dispensed"]
    if reference_candidates.empty:
        reference_candidates = batch_events
    reference_event = reference_candidates.iloc[
        int(rng.integers(0, len(reference_candidates)))
    ]
    reference_node = str(reference_event["node_id"])
    node_regions = nodes_df.set_index("node_id")["region"].to_dict()
    reference_region = node_regions[reference_node]

    if same_region:
        node_candidates = nodes_df.loc[
            (nodes_df["node_id"] != reference_node)
            & (nodes_df["region"] == reference_region),
            "node_id",
        ].tolist()
    else:
        node_candidates = nodes_df.loc[
            (nodes_df["node_id"] != reference_node)
            & (nodes_df["region"] != reference_region),
            "node_id",
        ].tolist()
    if not node_candidates:
        node_candidates = nodes_df.loc[nodes_df["node_id"] != reference_node, "node_id"].tolist()

    scan_node = str(rng.choice(sorted(node_candidates)))
    timestamp = pd.Timestamp(reference_event["timestamp"]) + pd.Timedelta(
        minutes=float(rng.uniform(1, max(2, minutes_window)))
    )
    new_event = _make_event(
        batch_id=batch_id,
        event_type="inspected",
        timestamp=timestamp,
        node_id=scan_node,
        related_node_id="",
        shipment_id="",
        config=config,
        rng=rng,
        note="Routine verification scan recorded.",
    )
    return pd.concat([events_df, pd.DataFrame([new_event])], ignore_index=True)


def _remove_custody_event(
    events_df: pd.DataFrame,
    batch_id: str,
    true_source_node_id: str,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, str]:
    batch_events = events_df.loc[events_df["batch_id"] == batch_id].copy()
    batch_events["timestamp"] = pd.to_datetime(batch_events["timestamp"])
    batch_events = batch_events.sort_values("timestamp")
    candidates = batch_events.loc[
        batch_events["event_type"].isin(["dispatched", "received"])
        & (batch_events["event_type"] != "dispensed")
        & (batch_events["node_id"] != true_source_node_id)
        & (batch_events["related_node_id"].fillna("") != true_source_node_id)
    ]
    if candidates.empty:
        candidates = batch_events.loc[
            batch_events["event_type"].isin(["dispatched", "received"])
        ].iloc[1:-1]
    if candidates.empty:
        return events_df, ""

    removed = candidates.iloc[int(rng.integers(0, len(candidates)))]
    removed_index = removed.name
    removed_event_id = str(removed["event_id"])
    if removed_event_id == "TMP":
        removed_event_id = f"row_{removed_index}"
    attacked_events = events_df.drop(index=removed_index)
    return attacked_events.copy(), removed_event_id


def _finalize_events(events_df: pd.DataFrame) -> pd.DataFrame:
    events = events_df.copy()
    events["related_node_id"] = events["related_node_id"].fillna("").astype(str)
    events["shipment_id"] = events["shipment_id"].fillna("").astype(str)
    events["timestamp"] = pd.to_datetime(events["timestamp"])
    events = events.sort_values(["batch_id", "timestamp", "event_type"]).reset_index(
        drop=True
    )
    events["event_id"] = [f"EV{index:08d}" for index in range(1, len(events) + 1)]
    events["timestamp"] = events["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return events[EVENT_COLUMNS]


def _make_labels(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    counterfeit_batch_ids: set[str],
    true_sources: dict[str, str],
    node_categories: dict[str, set[str]],
    batch_categories: dict[str, set[str]],
    edge_categories: dict[str, set[str]],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels_nodes = pd.DataFrame(
        {
            "node_id": nodes_df["node_id"],
            "node_risk_label": [
                1 if node_categories[str(node_id)] else 0
                for node_id in nodes_df["node_id"]
            ],
            "risk_categories": [
                ";".join(sorted(node_categories[str(node_id)]))
                for node_id in nodes_df["node_id"]
            ],
        }
    )

    priorities: list[int] = []
    authenticity: list[str] = []
    source_values: list[str] = []
    attack_values: list[str] = []
    for batch_id in batches_df["batch_id"]:
        batch_id = str(batch_id)
        categories = batch_categories[batch_id]
        is_counterfeit = batch_id in counterfeit_batch_ids
        authenticity.append("counterfeit" if is_counterfeit else "genuine")
        source_values.append(true_sources.get(batch_id, "") if is_counterfeit else "")
        attack_values.append(";".join(sorted(categories)))

        if not is_counterfeit:
            priority = 0
        elif "collusion" in categories:
            priority = 3
        elif len(categories.intersection({"custody_break", "route_deviation"})) >= 2:
            priority = 3
        elif categories.intersection({"custody_break", "route_deviation", "duplicate_scan"}):
            priority = 2
        else:
            priority = 1
        priorities.append(min(priority, int(config["attacks"]["inspection_priority_max"])))

    labels_batches = pd.DataFrame(
        {
            "batch_id": batches_df["batch_id"],
            "batch_authenticity": authenticity,
            "true_source_node_id": source_values,
            "attack_types": attack_values,
            "inspection_priority": priorities,
        }
    )

    labels_edges = pd.DataFrame(
        {
            "edge_id": edges_df["edge_id"],
            "source": edges_df["source"],
            "target": edges_df["target"],
            "edge_risk_label": [
                1 if edge_categories[str(edge_id)] else 0
                for edge_id in edges_df["edge_id"]
            ],
            "attack_types": [
                ";".join(sorted(edge_categories[str(edge_id)]))
                for edge_id in edges_df["edge_id"]
            ],
        }
    )

    return labels_nodes, labels_batches, labels_edges


def _check_no_raw_label_columns(*dataframes: pd.DataFrame) -> None:
    for dataframe in dataframes:
        leaked = LEAKAGE_COLUMNS.intersection(dataframe.columns)
        if leaked:
            raise ValueError(f"Raw data contains label leakage columns: {sorted(leaked)}")


def inject_attacks(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    events_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Inject configured integrity attacks and create separate labels."""
    _check_no_raw_label_columns(nodes_df, edges_df, batches_df, events_df)
    rng = _rng(config)
    attacks_config = config["attacks"]

    attacked_batches = batches_df.copy(deep=True)
    attacked_events = events_df.copy(deep=True)
    attacked_events["related_node_id"] = attacked_events["related_node_id"].fillna("")
    attacked_events["shipment_id"] = attacked_events["shipment_id"].fillna("")

    node_roles = nodes_df.set_index("node_id")["role"].astype(str).to_dict()
    adjacency, edge_lookup = _build_edge_maps(edges_df)
    pair_to_edge_id = {
        (str(edge["source"]), str(edge["target"])): str(edge["edge_id"])
        for edge in edges_df.to_dict("records")
    }

    node_categories: dict[str, set[str]] = defaultdict(set)
    batch_categories: dict[str, set[str]] = defaultdict(set)
    edge_categories: dict[str, set[str]] = defaultdict(set)
    true_sources: dict[str, str] = {}
    manifest_rows: list[dict[str, Any]] = []

    collusion_count = _rate_count(
        len(attacked_batches),
        float(attacks_config["collusion_rate"]),
    )
    collusion_pair = (
        _find_collusion_pair(edges_df, node_roles, adjacency, rng)
        if collusion_count > 0
        else None
    )
    required_nodes = set(collusion_pair or ())
    compromised_nodes = _select_compromised_nodes(
        nodes_df,
        config,
        rng,
        required_nodes,
        node_roles,
        adjacency,
    )
    for node_id in compromised_nodes:
        _add_category(node_categories, node_id, "source_candidate")

    counterfeit_count = _rate_count(
        len(attacked_batches),
        float(attacks_config["counterfeit_batch_rate"]),
    )
    batch_ids = attacked_batches["batch_id"].astype(str).tolist()
    counterfeit_batch_ids = set(_sample(batch_ids, counterfeit_count, rng))
    if not counterfeit_batch_ids:
        labels = _make_labels(
            nodes_df,
            edges_df,
            attacked_batches,
            counterfeit_batch_ids,
            true_sources,
            node_categories,
            batch_categories,
            edge_categories,
            config,
        )
        return (
            attacked_batches,
            _finalize_events(attacked_events),
            labels[0],
            labels[1],
            labels[2],
            pd.DataFrame(
                manifest_rows,
                columns=[
                    "attack_id",
                    "attack_type",
                    "batch_id",
                    "source_node_id",
                    "affected_node_id",
                    "source",
                    "target",
                    "details",
                ],
            ),
        )

    collusion_batch_ids: set[str] = set()
    if collusion_pair is not None and collusion_count > 0:
        collusion_batch_ids = set(
            _sample(sorted(counterfeit_batch_ids), collusion_count, rng)
        )
        for node_id in collusion_pair:
            _add_category(node_categories, node_id, "collusion")

    path_assignments: dict[str, list[str]] = {}
    source_candidates = [
        node_id
        for node_id in sorted(compromised_nodes)
        if _candidate_paths_to_pharmacy(node_id, node_roles, adjacency)
    ]
    if not source_candidates and compromised_nodes:
        source_candidates = sorted(compromised_nodes)

    for batch_id in sorted(counterfeit_batch_ids):
        if batch_id in collusion_batch_ids and collusion_pair is not None:
            source = collusion_pair[0]
            path = _choose_path(
                source,
                node_roles,
                adjacency,
                rng,
                required_prefix=collusion_pair,
            )
        else:
            source = str(rng.choice(source_candidates))
            path = _choose_path(source, node_roles, adjacency, rng)

        if path is None:
            raise ValueError(f"No valid downstream path for source node {source}.")

        true_sources[batch_id] = source
        path_assignments[batch_id] = path
        _add_category(batch_categories, batch_id, "source_injection")
        _add_category(node_categories, source, "source_candidate")
        for edge_id in _path_edge_ids(path[:2], edge_lookup):
            _add_category(edge_categories, edge_id, "source_injection")

    for batch_id in sorted(counterfeit_batch_ids):
        clone_serial = _choose_clone_serial(
            attacked_batches,
            batch_id,
            counterfeit_batch_ids,
            rng,
        )
        attacked_batches.loc[
            attacked_batches["batch_id"] == batch_id,
            "serialization_id",
        ] = clone_serial

    route_count = _rate_count(
        len(attacked_batches),
        float(attacks_config["route_deviation_rate"]),
    )
    route_batch_ids: set[str] = set()
    for batch_id in _sample(sorted(counterfeit_batch_ids), len(counterfeit_batch_ids), rng):
        if len(route_batch_ids) >= route_count:
            break
        source = true_sources[batch_id]
        current_path = path_assignments[batch_id]
        required_prefix = collusion_pair if batch_id in collusion_batch_ids else None
        alternate_path = _choose_alternate_path(
            source,
            current_path,
            node_roles,
            adjacency,
            rng,
            required_prefix=required_prefix,
        )
        if alternate_path is None:
            continue
        route_batch_ids.add(batch_id)
        path_assignments[batch_id] = alternate_path
        _add_category(batch_categories, batch_id, "route_deviation")
        for edge_id in _path_edge_ids(alternate_path, edge_lookup):
            _add_category(edge_categories, edge_id, "route_deviation")
        _add_manifest(
            manifest_rows,
            attack_type="route_deviation",
            batch_id=batch_id,
            source_node_id=source,
            affected_node_id=alternate_path[-1],
            details={
                "original_path": current_path,
                "modified_path": alternate_path,
            },
        )

    shipment_number = _next_shipment_number(attacked_events)
    for batch_id in sorted(counterfeit_batch_ids):
        source = true_sources[batch_id]
        path = path_assignments[batch_id]
        start_time = _event_start_time(attacked_events, batch_id) + pd.Timedelta(hours=2)
        new_rows, shipment_number = _rebuild_events_from_source(
            batch_id,
            source,
            path,
            start_time,
            edge_lookup,
            config,
            rng,
            shipment_number,
        )
        attacked_events = _replace_batch_events(attacked_events, batch_id, new_rows)
        _add_manifest(
            manifest_rows,
            attack_type="counterfeit_source",
            batch_id=batch_id,
            source_node_id=source,
            affected_node_id=path[-1],
            details={"path": path},
        )

    if collusion_pair is not None:
        edge_id = pair_to_edge_id[collusion_pair]
        _add_category(edge_categories, edge_id, "collusion")
        for batch_id in sorted(collusion_batch_ids):
            _add_category(batch_categories, batch_id, "collusion")
            _add_manifest(
                manifest_rows,
                attack_type="collusion",
                batch_id=batch_id,
                source_node_id=collusion_pair[0],
                affected_node_id=collusion_pair[1],
                source=collusion_pair[0],
                target=collusion_pair[1],
                details={"pair": list(collusion_pair), "path": path_assignments[batch_id]},
            )

    duplicate_count = _rate_count(
        len(attacked_batches),
        float(attacks_config["duplicate_scan_rate"]),
    )
    duplicate_candidates = sorted(counterfeit_batch_ids) + [
        batch_id for batch_id in batch_ids if batch_id not in counterfeit_batch_ids
    ]
    duplicate_batch_ids = _sample(duplicate_candidates, duplicate_count, rng)
    for batch_id in duplicate_batch_ids:
        attacked_events = _add_neutral_scan_event(
            attacked_events,
            batch_id,
            nodes_df,
            config,
            rng,
            int(attacks_config["duplicate_scan_time_window_minutes"]),
            same_region=False,
        )
        _add_category(batch_categories, batch_id, "duplicate_scan")
        _add_manifest(
            manifest_rows,
            attack_type="duplicate_scan",
            batch_id=batch_id,
            source_node_id=true_sources.get(batch_id, ""),
            details={"time_window_minutes": attacks_config["duplicate_scan_time_window_minutes"]},
        )

    custody_count = _rate_count(
        len(attacked_batches),
        float(attacks_config["custody_break_rate"]),
    )
    custody_batch_ids = _sample(sorted(counterfeit_batch_ids), custody_count, rng)
    for batch_id in custody_batch_ids:
        attacked_events, removed_event_id = _remove_custody_event(
            attacked_events,
            batch_id,
            true_sources[batch_id],
            rng,
        )
        if not removed_event_id:
            continue
        _add_category(batch_categories, batch_id, "custody_break")
        _add_manifest(
            manifest_rows,
            attack_type="custody_break",
            batch_id=batch_id,
            source_node_id=true_sources[batch_id],
            details={"removed_event_id": removed_event_id},
        )

    benign_count = _rate_count(
        len(attacked_batches),
        float(attacks_config["noise_rate"]),
    )
    genuine_candidates = [batch_id for batch_id in batch_ids if batch_id not in counterfeit_batch_ids]
    benign_batch_ids = _sample(genuine_candidates, benign_count, rng)
    for batch_id in benign_batch_ids:
        attacked_events = _add_neutral_scan_event(
            attacked_events,
            batch_id,
            nodes_df,
            config,
            rng,
            int(attacks_config["benign_rescan_time_window_minutes"]),
            same_region=True,
        )
        _add_category(batch_categories, batch_id, "benign_noise")
        _add_manifest(
            manifest_rows,
            attack_type="benign_noise",
            batch_id=batch_id,
            details={"time_window_minutes": attacks_config["benign_rescan_time_window_minutes"]},
        )

    attacked_events = _finalize_events(attacked_events)
    labels_nodes, labels_batches, labels_edges = _make_labels(
        nodes_df,
        edges_df,
        attacked_batches,
        counterfeit_batch_ids,
        true_sources,
        node_categories,
        batch_categories,
        edge_categories,
        config,
    )
    attack_manifest = pd.DataFrame(
        manifest_rows,
        columns=[
            "attack_id",
            "attack_type",
            "batch_id",
            "source_node_id",
            "affected_node_id",
            "source",
            "target",
            "details",
        ],
    )

    _check_no_raw_label_columns(nodes_df, edges_df, attacked_batches, attacked_events)
    return (
        attacked_batches,
        attacked_events,
        labels_nodes,
        labels_batches,
        labels_edges,
        attack_manifest,
    )


def save_attack_outputs(
    attacked_batches_df: pd.DataFrame,
    attacked_events_df: pd.DataFrame,
    labels_nodes_df: pd.DataFrame,
    labels_batches_df: pd.DataFrame,
    labels_edges_df: pd.DataFrame,
    attack_manifest_df: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    """Save attacked raw data plus separate ground-truth files."""
    data_dir = Path(config["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    attacked_batches_df.to_csv(data_dir / "batches.csv", index=False)
    attacked_events_df.to_csv(data_dir / "events.csv", index=False)
    labels_nodes_df.to_csv(data_dir / "labels_nodes.csv", index=False)
    labels_batches_df.to_csv(data_dir / "labels_batches.csv", index=False)
    labels_edges_df.to_csv(data_dir / "labels_edges.csv", index=False)
    attack_manifest_df.to_csv(data_dir / "attack_manifest.csv", index=False)
