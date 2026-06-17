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


def _ordered_batch_events(events_df: pd.DataFrame, batch_id: str) -> pd.DataFrame:
    """Return one batch's events in timestamp order with original row indices."""
    batch_events = events_df.loc[events_df["batch_id"] == batch_id].copy()
    batch_events["_row_index"] = batch_events.index
    batch_events["_timestamp"] = pd.to_datetime(batch_events["timestamp"])
    return batch_events.sort_values(["_timestamp", "_row_index"])


def _current_batch_path(events_df: pd.DataFrame, batch_id: str) -> list[str]:
    """Infer the ordered custody path from dispatch events."""
    batch_events = _ordered_batch_events(events_df, batch_id)
    dispatches = batch_events.loc[batch_events["event_type"] == "dispatched"]
    if dispatches.empty:
        return []
    return [str(dispatches.iloc[0]["node_id"])] + [
        str(value) for value in dispatches["related_node_id"].fillna("")
    ]


def _path_contains_pair(path: list[str], pair: tuple[str, str]) -> bool:
    """Return whether an ordered path contains a directed adjacent pair."""
    return any((source, target) == pair for source, target in zip(path[:-1], path[1:]))


def _same_length_path_with_pair(
    current_path: list[str],
    pair: tuple[str, str],
    adjacency: dict[str, list[str]],
) -> list[str] | None:
    """Return a same-length path to the same pharmacy that contains pair."""
    if _path_contains_pair(current_path, pair):
        return current_path
    if len(current_path) != 4:
        return None
    manufacturer = current_path[0]
    pharmacy = current_path[-1]
    if pair[0] not in adjacency.get(manufacturer, []):
        return None
    if pair[1] not in adjacency.get(pair[0], []):
        return None
    if pharmacy not in adjacency.get(pair[1], []):
        return None
    return [manufacturer, pair[0], pair[1], pharmacy]


def _visited_source_candidates(
    events_df: pd.DataFrame,
    batch_id: str,
    node_roles: dict[str, str],
    preferred_nodes: set[str],
) -> list[str]:
    """Find distributor or warehouse source candidates already in a batch trail."""
    batch_events = _ordered_batch_events(events_df, batch_id)
    seen: list[str] = []
    for node_id in batch_events["node_id"].astype(str):
        if node_id in seen:
            continue
        if node_roles.get(node_id) in {"distributor", "warehouse"}:
            seen.append(node_id)
    preferred = [node_id for node_id in seen if node_id in preferred_nodes]
    return preferred or seen


def _candidate_batches_with_sources(
    batch_ids: list[str],
    events_df: pd.DataFrame,
    node_roles: dict[str, str],
    preferred_nodes: set[str],
) -> dict[str, list[str]]:
    """Map batch IDs to viable true-source nodes already present in their trail."""
    result: dict[str, list[str]] = {}
    for batch_id in batch_ids:
        candidates = _visited_source_candidates(
            events_df,
            batch_id,
            node_roles,
            preferred_nodes,
        )
        if candidates:
            result[batch_id] = candidates
    return result


def _all_paths_to_final(
    source: str,
    final_node: str,
    node_count: int,
    adjacency: dict[str, list[str]],
) -> list[list[str]]:
    """Enumerate short acyclic paths from source to the same final node."""
    paths: list[list[str]] = []

    def visit(path: list[str]) -> None:
        if len(path) == node_count:
            if path[-1] == final_node:
                paths.append(path.copy())
            return
        for next_node in adjacency.get(path[-1], []):
            if next_node in path:
                continue
            visit(path + [next_node])

    visit([source])
    return paths


def _choose_same_length_alternate_path(
    events_df: pd.DataFrame,
    batch_id: str,
    adjacency: dict[str, list[str]],
    rng: np.random.Generator,
    required_node: str | None = None,
    required_pair: tuple[str, str] | None = None,
) -> list[str] | None:
    """Choose a valid same-length alternate path that preserves the final node."""
    current_path = _current_batch_path(events_df, batch_id)
    if len(current_path) < 2:
        return None
    candidates = [
        path
        for path in _all_paths_to_final(
            current_path[0],
            current_path[-1],
            len(current_path),
            adjacency,
        )
        if path != current_path
    ]
    if required_node is not None:
        candidates = [path for path in candidates if required_node in path[1:-1]]
    if required_pair is not None:
        candidates = [
            path for path in candidates if _path_contains_pair(path, required_pair)
        ]
    if not candidates:
        return None
    return list(candidates[int(rng.integers(0, len(candidates)))])


def _rewrite_batch_path_preserving_events(
    events_df: pd.DataFrame,
    batch_id: str,
    new_path: list[str],
    edge_lookup: dict[tuple[str, str], dict[str, Any]],
    config: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Rewrite transfer node references while preserving event count and order."""
    updated = events_df.copy()
    batch_events = _ordered_batch_events(updated, batch_id)
    dispatches = batch_events.loc[batch_events["event_type"] == "dispatched"]
    if len(dispatches) != len(new_path) - 1:
        return updated

    manufactured_indices = batch_events.loc[
        batch_events["event_type"] == "manufactured",
        "_row_index",
    ]
    if not manufactured_indices.empty:
        updated.loc[manufactured_indices, "node_id"] = new_path[0]
        updated.loc[manufactured_indices, "related_node_id"] = ""

    for transfer_index, dispatch in enumerate(dispatches.to_dict("records")):
        source = new_path[transfer_index]
        target = new_path[transfer_index + 1]
        edge = edge_lookup[(source, target)]
        transport_mode = str(edge["transport_mode"])
        shipment_id = str(dispatch["shipment_id"])
        dispatch_index = dispatch["_row_index"]
        updated.loc[dispatch_index, "node_id"] = source
        updated.loc[dispatch_index, "related_node_id"] = target
        updated.loc[dispatch_index, "temperature_c"] = _event_temperature(
            config,
            rng,
            transport_mode,
        )

        shipment_events = batch_events.loc[
            batch_events["shipment_id"].fillna("").astype(str) == shipment_id
        ]
        receipt_indices = shipment_events.loc[
            shipment_events["event_type"] == "received",
            "_row_index",
        ]
        if not receipt_indices.empty:
            updated.loc[receipt_indices, "node_id"] = target
            updated.loc[receipt_indices, "related_node_id"] = source
            updated.loc[receipt_indices, "temperature_c"] = _event_temperature(
                config,
                rng,
                transport_mode,
            )

        inspection_indices = shipment_events.loc[
            shipment_events["event_type"] == "inspected",
            "_row_index",
        ]
        if not inspection_indices.empty:
            updated.loc[inspection_indices, "node_id"] = target
            updated.loc[inspection_indices, "related_node_id"] = ""

    dispensed_indices = batch_events.loc[
        batch_events["event_type"] == "dispensed",
        "_row_index",
    ]
    if not dispensed_indices.empty:
        updated.loc[dispensed_indices, "node_id"] = new_path[-1]
        updated.loc[dispensed_indices, "related_node_id"] = ""

    return updated


def _find_collusion_pair_from_events(
    edges_df: pd.DataFrame,
    events_df: pd.DataFrame,
    node_roles: dict[str, str],
    adjacency: dict[str, list[str]],
    rng: np.random.Generator,
    min_shared_batches: int,
) -> tuple[str, str] | None:
    """Choose a distributor-warehouse pair that appears in clean journeys."""
    valid_pairs = {
        (str(edge["source"]), str(edge["target"]))
        for edge in edges_df.to_dict("records")
        if str(edge["source_role"]) == "distributor"
        and str(edge["target_role"]) == "warehouse"
        and any(
            path[:2] == [str(edge["source"]), str(edge["target"])]
            for path in _candidate_paths_to_pharmacy(
                str(edge["source"]),
                node_roles,
                adjacency,
            )
        )
    }
    batch_paths = [
        _current_batch_path(events_df, str(batch_id))
        for batch_id in sorted(events_df["batch_id"].astype(str).unique())
    ]
    candidates = [
        (
            sum(
                _same_length_path_with_pair(path, pair, adjacency) is not None
                for path in batch_paths
            ),
            pair,
        )
        for pair in valid_pairs
    ]
    feasible = [
        (count, pair) for count, pair in candidates if int(count) >= min_shared_batches
    ]
    if not feasible:
        return _find_collusion_pair(edges_df, node_roles, adjacency, rng)
    max_count = max(count for count, _ in feasible)
    best_pairs = sorted(pair for count, pair in feasible if count == max_count)
    return best_pairs[int(rng.integers(0, len(best_pairs)))]


def _apply_moderate_delay(
    events_df: pd.DataFrame,
    batch_id: str,
    config: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Apply a benign downstream delay while preserving timestamp order."""
    updated = events_df.copy()
    batch_events = _ordered_batch_events(updated, batch_id)
    candidates = batch_events.loc[batch_events["event_type"] != "manufactured"]
    if candidates.empty:
        return updated
    anchor = candidates.iloc[int(rng.integers(0, len(candidates)))]
    delay = _random_hours(rng, config["attacks"]["moderate_delay_hours"])
    affected = batch_events.loc[batch_events["_timestamp"] >= anchor["_timestamp"]]
    shifted = pd.to_datetime(updated.loc[affected["_row_index"], "timestamp"]) + delay
    updated.loc[affected["_row_index"], "timestamp"] = shifted.dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    return updated


def _apply_serialization_reissue(
    batches_df: pd.DataFrame,
    batch_id: str,
    genuine_batch_ids: list[str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Give a genuine batch a legitimate duplicate serialization reference."""
    updated = batches_df.copy()
    candidates = [candidate for candidate in genuine_batch_ids if candidate != batch_id]
    if not candidates:
        return updated
    donor_id = str(rng.choice(sorted(candidates)))
    donor_serial = str(
        updated.loc[updated["batch_id"] == donor_id, "serialization_id"].iloc[0]
    )
    updated.loc[updated["batch_id"] == batch_id, "serialization_id"] = donor_serial
    return updated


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


def _audit_event_count_overlap(
    events_df: pd.DataFrame,
    labels_batches_df: pd.DataFrame,
) -> None:
    """Reject attacked data if event counts perfectly reveal authenticity."""
    event_counts = events_df.groupby("batch_id").size().rename("event_count")
    audit = labels_batches_df.merge(
        event_counts,
        left_on="batch_id",
        right_index=True,
        how="left",
        validate="one_to_one",
    )
    if audit["event_count"].isna().any():
        raise ValueError("Some labeled batches have no events for event-count audit.")

    counterfeit_counts = audit.loc[
        audit["batch_authenticity"] == "counterfeit",
        "event_count",
    ].astype(int)
    genuine_counts = audit.loc[
        audit["batch_authenticity"] == "genuine",
        "event_count",
    ].astype(int)
    if len(counterfeit_counts) >= 30 and counterfeit_counts.nunique() < 3:
        raise ValueError("Counterfeit event_count must have at least three values.")
    if len(genuine_counts) >= 30 and genuine_counts.nunique() < 3:
        raise ValueError("Genuine event_count must have at least three values.")

    genuine_values = set(genuine_counts.tolist())
    counterfeit_values = set(counterfeit_counts.tolist())
    if not genuine_values.intersection(counterfeit_values):
        raise ValueError("Counterfeit and genuine event_count values must overlap.")

    overlap_count = int(counterfeit_counts.isin(genuine_values).sum())
    required_overlap = int(math.ceil(0.8 * len(counterfeit_counts)))
    if overlap_count < required_overlap:
        raise ValueError(
            "At least 80% of counterfeit batches must share an event_count "
            "with genuine batches."
        )

    y_true = (
        audit["batch_authenticity"].map({"genuine": 0, "counterfeit": 1}).astype(int)
    )
    counts = audit["event_count"].astype(float)
    for threshold in sorted(counts.unique()):
        low_positive = (counts <= threshold).astype(int)
        high_positive = (counts >= threshold).astype(int)
        if low_positive.equals(y_true) or high_positive.equals(y_true):
            raise ValueError("event_count perfectly separates batch authenticity.")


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
        _find_collusion_pair_from_events(
            edges_df,
            attacked_events,
            node_roles,
            adjacency,
            rng,
            max(int(attacks_config["collusion_min_shared_batches"]), collusion_count),
        )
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
    source_candidates_by_batch = _candidate_batches_with_sources(
        batch_ids,
        attacked_events,
        node_roles,
        compromised_nodes,
    )
    preferred_counterfeit_candidates = [
        batch_id
        for batch_id, candidates in source_candidates_by_batch.items()
        if set(candidates).intersection(compromised_nodes)
    ]
    fallback_counterfeit_candidates = [
        batch_id
        for batch_id in batch_ids
        if batch_id not in preferred_counterfeit_candidates
    ]
    collusion_seed_batch_ids: set[str] = set()
    if collusion_pair is not None and collusion_count > 0:
        collusion_seed_candidates = [
            batch_id
            for batch_id in preferred_counterfeit_candidates
            if _same_length_path_with_pair(
                _current_batch_path(attacked_events, batch_id),
                collusion_pair,
                adjacency,
            )
            is not None
        ]
        collusion_seed_batch_ids = set(
            _sample(
                collusion_seed_candidates,
                min(collusion_count, counterfeit_count),
                rng,
            )
        )

    counterfeit_batch_ids = set(collusion_seed_batch_ids)
    remaining_preferred_candidates = [
        batch_id
        for batch_id in preferred_counterfeit_candidates
        if batch_id not in counterfeit_batch_ids
    ]
    counterfeit_batch_ids.update(
        _sample(
            remaining_preferred_candidates,
            counterfeit_count - len(counterfeit_batch_ids),
            rng,
        )
    )
    if len(counterfeit_batch_ids) < counterfeit_count:
        needed = counterfeit_count - len(counterfeit_batch_ids)
        counterfeit_batch_ids.update(_sample(fallback_counterfeit_candidates, needed, rng))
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
        collusion_candidates = [
            batch_id
            for batch_id in sorted(counterfeit_batch_ids)
            if _same_length_path_with_pair(
                _current_batch_path(attacked_events, batch_id),
                collusion_pair,
                adjacency,
            )
            is not None
        ]
        collusion_batch_ids = set(
            _sample(collusion_candidates, collusion_count, rng)
        )
        for node_id in collusion_pair:
            _add_category(node_categories, node_id, "collusion")

    path_assignments: dict[str, list[str]] = {}
    subtle_count = min(
        int(attacks_config["subtle_counterfeit_min_count"]),
        len(counterfeit_batch_ids),
    )
    subtle_batch_ids = set(_sample(sorted(counterfeit_batch_ids), subtle_count, rng))

    for batch_id in sorted(counterfeit_batch_ids):
        if batch_id in collusion_batch_ids and collusion_pair is not None:
            collusion_path = _same_length_path_with_pair(
                _current_batch_path(attacked_events, batch_id),
                collusion_pair,
                adjacency,
            )
            if collusion_path is None:
                raise ValueError(f"No collusion path available for {batch_id}.")
            attacked_events = _rewrite_batch_path_preserving_events(
                attacked_events,
                batch_id,
                collusion_path,
                edge_lookup,
                config,
                rng,
            )
            source = collusion_pair[0]
        else:
            source_options = [
                node_id
                for node_id in source_candidates_by_batch.get(batch_id, [])
                if node_id in compromised_nodes
            ]
            if not source_options:
                for required_node in _sample(sorted(compromised_nodes), len(compromised_nodes), rng):
                    alternate_path = _choose_same_length_alternate_path(
                        attacked_events,
                        batch_id,
                        adjacency,
                        rng,
                        required_node=required_node,
                    )
                    if alternate_path is None:
                        continue
                    attacked_events = _rewrite_batch_path_preserving_events(
                        attacked_events,
                        batch_id,
                        alternate_path,
                        edge_lookup,
                        config,
                        rng,
                    )
                    source_options = [required_node]
                    break
            if not source_options:
                source_options = source_candidates_by_batch.get(batch_id, [])
            if not source_options:
                raise ValueError(f"No viable source node in batch trail for {batch_id}.")
            source = str(rng.choice(sorted(source_options)))

        path = _current_batch_path(attacked_events, batch_id)
        if source not in path:
            raise ValueError(f"True source {source} is not present in batch {batch_id}.")
        true_sources[batch_id] = source
        path_assignments[batch_id] = path
        _add_category(batch_categories, batch_id, "source_injection")
        _add_category(node_categories, source, "source_candidate")
        source_index = path.index(source)
        if source_index < len(path) - 1:
            edge_id = pair_to_edge_id.get((path[source_index], path[source_index + 1]))
            if edge_id is not None:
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
    subtle_protected = set(subtle_batch_ids)
    non_subtle_counterfeits = sorted(counterfeit_batch_ids - subtle_protected)
    genuine_candidates = [
        batch_id for batch_id in batch_ids if batch_id not in counterfeit_batch_ids
    ]
    genuine_route_target = min(
        int(attacks_config["genuine_route_deviation_min_count"]),
        route_count,
        len(genuine_candidates),
    )
    counterfeit_route_target = min(
        max(0, route_count - genuine_route_target),
        len(non_subtle_counterfeits),
    )
    for batch_id in _sample(non_subtle_counterfeits, len(non_subtle_counterfeits), rng):
        if len(route_batch_ids) >= route_count:
            break
        if len(route_batch_ids) >= counterfeit_route_target:
            break
        required_pair = collusion_pair if batch_id in collusion_batch_ids else None
        alternate_path = _choose_same_length_alternate_path(
            attacked_events,
            batch_id,
            adjacency,
            rng,
            required_node=true_sources[batch_id],
            required_pair=required_pair,
        )
        if alternate_path is None:
            continue
        current_path = path_assignments[batch_id]
        attacked_events = _rewrite_batch_path_preserving_events(
            attacked_events,
            batch_id,
            alternate_path,
            edge_lookup,
            config,
            rng,
        )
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

    genuine_route_batch_ids: set[str] = set()
    remaining_route_count = route_count - len(route_batch_ids)
    for batch_id in _sample(genuine_candidates, len(genuine_candidates), rng):
        if len(genuine_route_batch_ids) >= remaining_route_count:
            break
        alternate_path = _choose_same_length_alternate_path(
            attacked_events,
            batch_id,
            adjacency,
            rng,
        )
        if alternate_path is None:
            continue
        current_path = _current_batch_path(attacked_events, batch_id)
        attacked_events = _rewrite_batch_path_preserving_events(
            attacked_events,
            batch_id,
            alternate_path,
            edge_lookup,
            config,
            rng,
        )
        genuine_route_batch_ids.add(batch_id)
        _add_category(batch_categories, batch_id, "benign_noise")
        for edge_id in _path_edge_ids(alternate_path, edge_lookup):
            _add_category(edge_categories, edge_id, "benign_alternate_route")
        _add_manifest(
            manifest_rows,
            attack_type="route_deviation",
            batch_id=batch_id,
            affected_node_id=alternate_path[-1],
            details={
                "original_path": current_path,
                "modified_path": alternate_path,
                "benign": True,
                "irregularity_type": "valid_alternate_route",
            },
        )

    for batch_id in sorted(counterfeit_batch_ids):
        source = true_sources[batch_id]
        path = path_assignments[batch_id]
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
    duplicate_counterfeit_target = min(
        duplicate_count,
        int(attacks_config["counterfeit_duplicate_scan_max_count"]),
        len(non_subtle_counterfeits),
    )
    duplicate_counterfeit_batch_ids = set(
        _sample(non_subtle_counterfeits, duplicate_counterfeit_target, rng)
    )
    duplicate_genuine_target = max(0, duplicate_count - len(duplicate_counterfeit_batch_ids))
    duplicate_genuine_batch_ids = set(
        _sample(genuine_candidates, duplicate_genuine_target, rng)
    )
    for batch_id in sorted(duplicate_counterfeit_batch_ids | duplicate_genuine_batch_ids):
        is_counterfeit_duplicate = batch_id in duplicate_counterfeit_batch_ids
        attacked_events = _add_neutral_scan_event(
            attacked_events,
            batch_id,
            nodes_df,
            config,
            rng,
            int(attacks_config["duplicate_scan_time_window_minutes"]),
            same_region=not is_counterfeit_duplicate,
        )
        _add_category(
            batch_categories,
            batch_id,
            "duplicate_scan" if is_counterfeit_duplicate else "benign_noise",
        )
        _add_manifest(
            manifest_rows,
            attack_type="duplicate_scan",
            batch_id=batch_id,
            source_node_id=true_sources.get(batch_id, ""),
            details={
                "time_window_minutes": attacks_config["duplicate_scan_time_window_minutes"],
                "benign": not is_counterfeit_duplicate,
            },
        )

    custody_count = _rate_count(
        len(attacked_batches),
        float(attacks_config["custody_break_rate"]),
    )
    custody_counterfeit_target = min(
        custody_count,
        int(attacks_config["counterfeit_custody_break_target_count"]),
        len(non_subtle_counterfeits),
    )
    custody_genuine_target = min(
        max(0, custody_count - custody_counterfeit_target),
        int(attacks_config["genuine_custody_break_target_count"]),
        len(genuine_candidates),
    )
    if custody_counterfeit_target + custody_genuine_target < custody_count:
        custody_genuine_target = min(
            len(genuine_candidates),
            custody_genuine_target
            + custody_count
            - custody_counterfeit_target
            - custody_genuine_target,
        )
    custody_counterfeit_batch_ids: set[str] = set()
    for batch_id in _sample(non_subtle_counterfeits, len(non_subtle_counterfeits), rng):
        if len(custody_counterfeit_batch_ids) >= custody_counterfeit_target:
            break
        attacked_events, removed_event_id = _remove_custody_event(
            attacked_events,
            batch_id,
            true_sources[batch_id],
            rng,
        )
        if not removed_event_id:
            continue
        custody_counterfeit_batch_ids.add(batch_id)
        _add_category(batch_categories, batch_id, "custody_break")
        _add_manifest(
            manifest_rows,
            attack_type="custody_break",
            batch_id=batch_id,
            source_node_id=true_sources[batch_id],
            details={"removed_event_id": removed_event_id},
        )

    custody_genuine_batch_ids: set[str] = set()
    for batch_id in _sample(genuine_candidates, len(genuine_candidates), rng):
        if len(custody_genuine_batch_ids) >= custody_genuine_target:
            break
        attacked_events, removed_event_id = _remove_custody_event(
            attacked_events,
            batch_id,
            "",
            rng,
        )
        if not removed_event_id:
            continue
        custody_genuine_batch_ids.add(batch_id)
        _add_category(batch_categories, batch_id, "benign_noise")
        _add_manifest(
            manifest_rows,
            attack_type="custody_break",
            batch_id=batch_id,
            details={
                "removed_event_id": removed_event_id,
                "benign": True,
                "irregularity_type": "benign_administrative_missing_handover",
            },
        )

    benign_count = _rate_count(
        len(attacked_batches),
        float(attacks_config["noise_rate"]),
    )
    benign_batch_ids = _sample(genuine_candidates, benign_count, rng)
    benign_types = [
        "optional_extra_inspection",
        "same_region_verification_rescan",
        "moderate_delay",
        "serialization_correction_reissue",
    ]
    for index, batch_id in enumerate(benign_batch_ids):
        irregularity_type = benign_types[index % len(benign_types)]
        if irregularity_type in {
            "optional_extra_inspection",
            "same_region_verification_rescan",
        }:
            attacked_events = _add_neutral_scan_event(
                attacked_events,
                batch_id,
                nodes_df,
                config,
                rng,
                int(attacks_config["benign_rescan_time_window_minutes"]),
                same_region=True,
            )
        elif irregularity_type == "moderate_delay":
            attacked_events = _apply_moderate_delay(
                attacked_events,
                batch_id,
                config,
                rng,
            )
        else:
            attacked_batches = _apply_serialization_reissue(
                attacked_batches,
                batch_id,
                genuine_candidates,
                rng,
            )
        _add_category(batch_categories, batch_id, "benign_noise")
        _add_manifest(
            manifest_rows,
            attack_type="benign_noise",
            batch_id=batch_id,
            details={
                "time_window_minutes": attacks_config["benign_rescan_time_window_minutes"],
                "irregularity_type": irregularity_type,
            },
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
    _audit_event_count_overlap(attacked_events, labels_batches)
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
