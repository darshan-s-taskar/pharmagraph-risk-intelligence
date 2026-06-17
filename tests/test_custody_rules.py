"""Tests for deterministic custody-rule validators."""

from __future__ import annotations

import copy
from typing import Any

import pandas as pd
import pytest

from src.config import load_config
from src.ledger.custody_rules import (
    GROUND_TRUTH_COLUMNS,
    VIOLATION_COLUMNS,
    detect_duplicate_serial_scans,
    detect_impossible_timestamp_order,
    detect_missing_handovers,
    run_custody_rules,
)


class StubLedger:
    """Tiny ledger stand-in for rule orchestration tests."""

    def __init__(self, events_df: pd.DataFrame) -> None:
        self.events_df = events_df

    def get_all_events(self) -> pd.DataFrame:
        return self.events_df.copy()


def _config() -> dict[str, Any]:
    config = copy.deepcopy(load_config())
    config["custody_rules"]["duplicate_scan_window_minutes"] = 30
    return config


def _nodes() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"node_id": "M001", "role": "manufacturer", "region": "North"},
            {"node_id": "D001", "role": "distributor", "region": "North"},
            {"node_id": "W001", "role": "warehouse", "region": "South"},
            {"node_id": "P001", "role": "pharmacy", "region": "South"},
            {"node_id": "P002", "role": "pharmacy", "region": "East"},
        ]
    )


def _batches(serial_b2: str = "SER00000002") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"batch_id": "B000001", "serialization_id": "SER00000001"},
            {"batch_id": "B000002", "serialization_id": serial_b2},
        ]
    )


def _event(
    event_id: str,
    batch_id: str,
    event_type: str,
    timestamp: str,
    node_id: str,
    related_node_id: str = "",
    shipment_id: str = "",
) -> dict[str, object]:
    return {
        "event_id": event_id,
        "batch_id": batch_id,
        "event_type": event_type,
        "timestamp": timestamp,
        "node_id": node_id,
        "related_node_id": related_node_id,
        "shipment_id": shipment_id,
        "scan_count": 1,
        "temperature_c": 22.0,
        "notes": "Normal custody event",
    }


def _complete_journey() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _event("EV00000001", "B000001", "manufactured", "2025-01-01 00:00:00", "M001"),
            _event(
                "EV00000002",
                "B000001",
                "dispatched",
                "2025-01-01 01:00:00",
                "M001",
                "D001",
                "S00000001",
            ),
            _event(
                "EV00000003",
                "B000001",
                "received",
                "2025-01-01 03:00:00",
                "D001",
                "M001",
                "S00000001",
            ),
            _event(
                "EV00000004",
                "B000001",
                "dispatched",
                "2025-01-01 04:00:00",
                "D001",
                "P001",
                "S00000002",
            ),
            _event(
                "EV00000005",
                "B000001",
                "received",
                "2025-01-01 06:00:00",
                "P001",
                "D001",
                "S00000002",
            ),
            _event("EV00000006", "B000001", "dispensed", "2025-01-01 08:00:00", "P001"),
        ]
    )


def test_duplicate_serial_rule_fires_for_different_nodes_within_window() -> None:
    events = pd.DataFrame(
        [
            _event("EV00000001", "B000001", "inspected", "2025-01-01 00:00:00", "D001"),
            _event("EV00000002", "B000001", "inspected", "2025-01-01 00:20:00", "W001"),
        ]
    )

    violations = detect_duplicate_serial_scans(events, _batches(), _nodes(), _config())

    assert set(violations["rule_name"]) == {"duplicate_serial_scan"}
    assert len(violations) == 2


def test_duplicate_serial_rule_detects_cloned_serial_across_batches() -> None:
    events = pd.DataFrame(
        [
            _event("EV00000001", "B000001", "inspected", "2025-01-01 00:00:00", "D001"),
            _event("EV00000002", "B000002", "inspected", "2025-01-01 00:10:00", "P002"),
        ]
    )

    violations = detect_duplicate_serial_scans(
        events,
        _batches(serial_b2="SER00000001"),
        _nodes(),
        _config(),
    )

    assert set(violations["batch_id"]) == {"B000001", "B000002"}


def test_duplicate_serial_rule_ignores_same_node_and_outside_window() -> None:
    same_node = pd.DataFrame(
        [
            _event("EV00000001", "B000001", "inspected", "2025-01-01 00:00:00", "D001"),
            _event("EV00000002", "B000001", "inspected", "2025-01-01 00:10:00", "D001"),
        ]
    )
    outside_window = pd.DataFrame(
        [
            _event("EV00000003", "B000001", "inspected", "2025-01-01 00:00:00", "D001"),
            _event("EV00000004", "B000001", "inspected", "2025-01-01 02:00:00", "W001"),
        ]
    )

    assert detect_duplicate_serial_scans(
        same_node,
        _batches(),
        _nodes(),
        _config(),
    ).empty
    assert detect_duplicate_serial_scans(
        outside_window,
        _batches(),
        _nodes(),
        _config(),
    ).empty


def test_impossible_timestamp_rule_fires_and_clean_order_is_silent() -> None:
    bad = pd.DataFrame(
        [
            _event(
                "EV00000001",
                "B000001",
                "dispatched",
                "2025-01-01 02:00:00",
                "D001",
                "W001",
                "S00000001",
            ),
            _event(
                "EV00000002",
                "B000001",
                "received",
                "2025-01-01 01:00:00",
                "W001",
                "D001",
                "S00000001",
            ),
        ]
    )
    good = bad.copy()
    good.loc[good["event_type"] == "received", "timestamp"] = "2025-01-01 03:00:00"

    assert not detect_impossible_timestamp_order(bad, _config()).empty
    assert detect_impossible_timestamp_order(good, _config()).empty


def test_missing_handover_fires_for_dispatch_or_receipt_without_pair() -> None:
    dispatch_only = pd.DataFrame(
        [
            _event(
                "EV00000001",
                "B000001",
                "dispatched",
                "2025-01-01 00:00:00",
                "D001",
                "W001",
                "S00000001",
            )
        ]
    )
    receipt_only = pd.DataFrame(
        [
            _event(
                "EV00000002",
                "B000001",
                "received",
                "2025-01-01 00:00:00",
                "W001",
                "D001",
                "S00000002",
            )
        ]
    )

    assert not detect_missing_handovers(dispatch_only, _batches(), _config()).empty
    assert not detect_missing_handovers(receipt_only, _batches(), _config()).empty


def test_missing_handover_complete_pair_and_clean_journey_are_silent() -> None:
    complete_pair = pd.DataFrame(
        [
            _event(
                "EV00000001",
                "B000001",
                "dispatched",
                "2025-01-01 00:00:00",
                "D001",
                "W001",
                "S00000001",
            ),
            _event(
                "EV00000002",
                "B000001",
                "received",
                "2025-01-01 01:00:00",
                "W001",
                "D001",
                "S00000001",
            ),
        ]
    )

    assert detect_missing_handovers(complete_pair, _batches(), _config()).empty
    assert run_custody_rules(
        StubLedger(_complete_journey()),
        _batches(),
        _nodes(),
        _config(),
    ).empty


def test_run_custody_rules_schema_unique_ids_and_no_ground_truth_columns() -> None:
    events = pd.DataFrame(
        [
            _event("EV00000001", "B000001", "inspected", "2025-01-01 00:00:00", "D001"),
            _event("EV00000002", "B000001", "inspected", "2025-01-01 00:10:00", "W001"),
        ]
    )

    first = run_custody_rules(StubLedger(events), _batches(), _nodes(), _config())
    second = run_custody_rules(StubLedger(events), _batches(), _nodes(), _config())

    assert list(first.columns) == VIOLATION_COLUMNS
    assert first["violation_id"].is_unique
    assert list(first["violation_id"]) == list(second["violation_id"])
    assert GROUND_TRUTH_COLUMNS.isdisjoint(first.columns)


def test_rule_functions_do_not_require_or_read_label_files(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_read_csv(*args: object, **kwargs: object) -> None:
        raise AssertionError("rule function attempted to read a file")

    monkeypatch.setattr(pd, "read_csv", fail_read_csv)

    assert detect_missing_handovers(
        _complete_journey(),
        _batches(),
        _config(),
    ).empty
