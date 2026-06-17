"""Deterministic custody-rule validators for operational ledger events."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.ledger.ledger import EventLedger


VIOLATION_COLUMNS = [
    "violation_id",
    "batch_id",
    "node_id",
    "rule_name",
    "severity",
    "event_id",
    "related_event_id",
    "details",
]

GROUND_TRUTH_COLUMNS = {
    "batch_authenticity",
    "node_risk_label",
    "edge_risk_label",
    "true_source_node_id",
    "attack_type",
    "compromised",
    "is_counterfeit",
    "inspection_priority",
}


def detect_duplicate_serial_scans(
    events_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Detect the same serialization at different nodes in a short window."""
    _reject_ground_truth_columns(events_df, batches_df, nodes_df)
    rules_config = config["custody_rules"]
    severity = rules_config["severity"]["duplicate_serial_scan"]
    window = pd.Timedelta(minutes=int(rules_config["duplicate_scan_window_minutes"]))
    scan_event_types = set(rules_config["scan_event_types"])
    min_nodes = int(rules_config["duplicate_scan_min_distinct_nodes"])

    work = events_df.loc[events_df["event_type"].isin(scan_event_types)].copy()
    if work.empty:
        return _empty_violations()

    work = work.merge(
        batches_df[["batch_id", "serialization_id"]],
        on="batch_id",
        how="left",
    )
    work = work.merge(
        nodes_df[["node_id", "region"]],
        on="node_id",
        how="left",
    )
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work = work.dropna(subset=["serialization_id", "timestamp"])
    work = work.sort_values(["serialization_id", "timestamp", "event_id"])

    rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for _, group in work.groupby("serialization_id", sort=True):
        if group["node_id"].nunique() < min_nodes:
            continue
        records = group.to_dict("records")
        for left_index, left in enumerate(records):
            for right in records[left_index + 1 :]:
                elapsed = right["timestamp"] - left["timestamp"]
                if elapsed > window:
                    break
                if left["node_id"] == right["node_id"]:
                    continue
                pair = tuple(sorted([str(left["event_id"]), str(right["event_id"])]))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                minutes = int(round(elapsed.total_seconds() / 60))
                details = (
                    f"Same serialization observed at {left['node_id']} and "
                    f"{right['node_id']} within {minutes} minutes."
                )
                rows.append(
                    _violation(
                        batch_id=left["batch_id"],
                        node_id=left["node_id"],
                        rule_name="duplicate_serial_scan",
                        severity=severity,
                        event_id=left["event_id"],
                        related_event_id=right["event_id"],
                        details=details,
                    )
                )
                rows.append(
                    _violation(
                        batch_id=right["batch_id"],
                        node_id=right["node_id"],
                        rule_name="duplicate_serial_scan",
                        severity=severity,
                        event_id=right["event_id"],
                        related_event_id=left["event_id"],
                        details=details,
                    )
                )

    return _violations_from_rows(rows)


def detect_impossible_timestamp_order(
    events_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Detect received events earlier than their dispatch."""
    _reject_ground_truth_columns(events_df)
    severity = config["custody_rules"]["severity"]["impossible_timestamp_order"]
    work = _events_with_timestamps(events_df)
    work = work.loc[work["shipment_id"].fillna("").astype(str) != ""]

    rows: list[dict[str, Any]] = []
    for shipment_id, group in work.groupby("shipment_id", sort=True):
        dispatches = _sorted_events(group.loc[group["event_type"] == "dispatched"])
        receipts = _sorted_events(group.loc[group["event_type"] == "received"])
        if dispatches.empty or receipts.empty:
            continue
        dispatch = dispatches.iloc[0]
        receipt = receipts.iloc[0]
        if receipt["timestamp"] < dispatch["timestamp"]:
            rows.append(
                _violation(
                    batch_id=receipt["batch_id"],
                    node_id=receipt["node_id"],
                    rule_name="impossible_timestamp_order",
                    severity=severity,
                    event_id=receipt["event_id"],
                    related_event_id=dispatch["event_id"],
                    details=(
                        f"Shipment {shipment_id} was received before its "
                        "dispatch timestamp."
                    ),
                )
            )

    return _violations_from_rows(rows)


def detect_missing_handovers(
    events_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Detect incomplete or inconsistent custody transfer pairs."""
    _reject_ground_truth_columns(events_df, batches_df)
    severity = config["custody_rules"]["severity"]["missing_handover"]
    work = _events_with_timestamps(events_df)
    rows: list[dict[str, Any]] = []

    transfers = work.loc[work["shipment_id"].fillna("").astype(str) != ""]
    for shipment_id, group in transfers.groupby("shipment_id", sort=True):
        dispatches = _sorted_events(group.loc[group["event_type"] == "dispatched"])
        receipts = _sorted_events(group.loc[group["event_type"] == "received"])
        if dispatches.empty and not receipts.empty:
            receipt = receipts.iloc[0]
            rows.append(
                _violation(
                    batch_id=receipt["batch_id"],
                    node_id=receipt["node_id"],
                    rule_name="missing_handover",
                    severity=severity,
                    event_id=receipt["event_id"],
                    related_event_id="",
                    details=f"Shipment {shipment_id} has receipt without dispatch.",
                )
            )
            continue
        if receipts.empty and not dispatches.empty:
            dispatch = dispatches.iloc[0]
            rows.append(
                _violation(
                    batch_id=dispatch["batch_id"],
                    node_id=dispatch["node_id"],
                    rule_name="missing_handover",
                    severity=severity,
                    event_id=dispatch["event_id"],
                    related_event_id="",
                    details=f"Shipment {shipment_id} has dispatch without receipt.",
                )
            )
            continue
        if dispatches.empty or receipts.empty:
            continue

        dispatch = dispatches.iloc[0]
        receipt = receipts.iloc[0]
        dispatch_target = _clean_text(dispatch["related_node_id"])
        receipt_source = _clean_text(receipt["related_node_id"])
        if (
            (dispatch_target and dispatch_target != receipt["node_id"])
            or (receipt_source and receipt_source != dispatch["node_id"])
        ):
            rows.append(
                _violation(
                    batch_id=receipt["batch_id"],
                    node_id=receipt["node_id"],
                    rule_name="missing_handover",
                    severity=severity,
                    event_id=receipt["event_id"],
                    related_event_id=dispatch["event_id"],
                    details=f"Shipment {shipment_id} has inconsistent handover nodes.",
                )
            )

    for batch_id, group in work.groupby("batch_id", sort=True):
        batch_events = _sorted_events(group)
        for _, event in batch_events.loc[
            batch_events["event_type"] == "dispensed"
        ].iterrows():
            node_id = str(event["node_id"])
            if node_id.startswith("M"):
                continue
            earlier = batch_events.loc[batch_events["timestamp"] < event["timestamp"]]
            has_receipt_at_node = (
                (earlier["event_type"] == "received") & (earlier["node_id"] == node_id)
            ).any()
            if not has_receipt_at_node:
                rows.append(
                    _violation(
                        batch_id=batch_id,
                        node_id=node_id,
                        rule_name="missing_handover",
                        severity=severity,
                        event_id=event["event_id"],
                        related_event_id="",
                        details=(
                            f"Batch {batch_id} was dispensed at {node_id} "
                            "without an earlier receipt there."
                        ),
                    )
                )

    return _violations_from_rows(rows)


def run_custody_rules(
    ledger: EventLedger,
    batches_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Run all deterministic custody rules over ledger events."""
    events_df = ledger.get_all_events()
    rule_outputs = [
        detect_duplicate_serial_scans(events_df, batches_df, nodes_df, config),
        detect_impossible_timestamp_order(events_df, config),
        detect_missing_handovers(events_df, batches_df, config),
    ]
    non_empty = [df for df in rule_outputs if not df.empty]
    if not non_empty:
        return _empty_violations()

    violations = pd.concat(non_empty, ignore_index=True)
    violations = violations.drop_duplicates(
        subset=[column for column in VIOLATION_COLUMNS if column != "violation_id"]
    )
    violations = violations.sort_values(
        ["batch_id", "rule_name", "event_id", "related_event_id"],
        kind="stable",
    ).reset_index(drop=True)
    violations["violation_id"] = [
        f"V{index:06d}" for index in range(1, len(violations) + 1)
    ]
    return violations[VIOLATION_COLUMNS]


def save_violations(
    violations_df: pd.DataFrame,
    config: dict[str, Any],
) -> Path:
    """Save custody rule violations to data/violations.csv."""
    data_dir = Path(config["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    output_path = data_dir / "violations.csv"
    violations_df.to_csv(output_path, index=False)
    return output_path


def _violation(
    batch_id: Any,
    node_id: Any,
    rule_name: str,
    severity: str,
    event_id: Any,
    related_event_id: Any,
    details: str,
) -> dict[str, str]:
    return {
        "violation_id": "",
        "batch_id": _clean_text(batch_id),
        "node_id": _clean_text(node_id),
        "rule_name": rule_name,
        "severity": severity,
        "event_id": _clean_text(event_id),
        "related_event_id": _clean_text(related_event_id),
        "details": details,
    }


def _violations_from_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return _empty_violations()
    return pd.DataFrame(rows, columns=VIOLATION_COLUMNS)


def _empty_violations() -> pd.DataFrame:
    return pd.DataFrame(columns=VIOLATION_COLUMNS)


def _events_with_timestamps(events_df: pd.DataFrame) -> pd.DataFrame:
    events = events_df.copy()
    events["related_node_id"] = events["related_node_id"].fillna("").astype(str)
    events["shipment_id"] = events["shipment_id"].fillna("").astype(str)
    events["timestamp"] = pd.to_datetime(events["timestamp"], errors="coerce")
    return events.dropna(subset=["timestamp"])


def _sorted_events(events_df: pd.DataFrame) -> pd.DataFrame:
    return events_df.sort_values(["timestamp", "event_id"], kind="stable")


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def _reject_ground_truth_columns(*dataframes: pd.DataFrame) -> None:
    for dataframe in dataframes:
        leaked = GROUND_TRUTH_COLUMNS.intersection(dataframe.columns)
        if leaked:
            raise ValueError(
                f"Custody rules received ground-truth columns: {sorted(leaked)}"
            )
