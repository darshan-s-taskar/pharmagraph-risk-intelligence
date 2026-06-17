"""Tests for the SQLite hash-chained event ledger."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.ledger.ledger import EVENT_FIELDS, EventLedger


GENESIS_HASH = "0" * 64


def _event(
    event_id: str,
    batch_id: str = "B000001",
    event_type: str = "manufactured",
    timestamp: str = "2025-01-01 00:00:00",
    node_id: str = "M001",
    related_node_id: str = "",
    shipment_id: str = "",
    notes: str = "Normal custody event",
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
        "notes": notes,
    }


def _ledger(tmp_path: Path) -> EventLedger:
    return EventLedger(tmp_path / "ledger.sqlite", GENESIS_HASH)


def _write_events_csv(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _hashes(ledger: EventLedger) -> list[str]:
    with sqlite3.connect(ledger.db_path) as connection:
        return [
            row[0]
            for row in connection.execute(
                "SELECT record_hash FROM ledger_events ORDER BY ledger_id"
            ).fetchall()
        ]


def test_ledger_schema_initializes_successfully(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger.initialize()

    with sqlite3.connect(ledger.db_path) as connection:
        table = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = 'ledger_events'
            """
        ).fetchone()

    assert table is not None
    assert ledger.verify_chain() is True


def test_append_event_inserts_one_event_and_valid_chain(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    record_hash = ledger.append_event(_event("EV00000001"))

    all_events = ledger.get_all_events()
    assert len(all_events) == 1
    assert len(record_hash) == 64
    assert ledger.verify_chain() is True


def test_multiple_events_create_linked_hash_chain(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger.append_event(_event("EV00000001"))
    ledger.append_event(
        _event(
            "EV00000002",
            event_type="dispatched",
            timestamp="2025-01-01 01:00:00",
            related_node_id="D001",
            shipment_id="S00000001",
        )
    )

    with sqlite3.connect(ledger.db_path) as connection:
        first_hash, second_previous = connection.execute(
            """
            SELECT first.record_hash, second.previous_hash
            FROM ledger_events first
            JOIN ledger_events second ON second.ledger_id = first.ledger_id + 1
            """
        ).fetchone()

    assert second_previous == first_hash
    assert ledger.verify_chain() is True


@pytest.mark.parametrize("field", ["timestamp", "node_id", "event_type", "notes"])
def test_manual_tampering_breaks_verification(tmp_path: Path, field: str) -> None:
    ledger = _ledger(tmp_path)
    ledger.append_event(_event("EV00000001"))
    ledger.append_event(_event("EV00000002", timestamp="2025-01-01 01:00:00"))

    with sqlite3.connect(ledger.db_path) as connection:
        connection.execute(
            f"UPDATE ledger_events SET {field} = ? WHERE ledger_id = 1",
            ("tampered",),
        )

    assert ledger.verify_chain() is False


def test_get_batch_history_filters_and_preserves_order(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger.append_event(_event("EV00000001", batch_id="B000001"))
    ledger.append_event(_event("EV00000002", batch_id="B000002"))
    ledger.append_event(
        _event(
            "EV00000003",
            batch_id="B000001",
            event_type="dispensed",
            timestamp="2025-01-02 00:00:00",
            node_id="P001",
        )
    )

    history = ledger.get_batch_history("B000001")

    assert list(history["batch_id"]) == ["B000001", "B000001"]
    assert list(history["event_id"]) == ["EV00000001", "EV00000003"]


def test_load_from_csv_count_reset_and_duplicate_protection(tmp_path: Path) -> None:
    csv_path = tmp_path / "events.csv"
    rows = [
        _event("EV00000001"),
        _event("EV00000002", timestamp="2025-01-01 01:00:00"),
    ]
    _write_events_csv(csv_path, rows)
    ledger = _ledger(tmp_path)

    assert ledger.load_from_csv(csv_path, reset=True) == 2
    assert ledger.load_from_csv(csv_path, reset=True) == 2
    assert len(ledger.get_all_events()) == 2

    with pytest.raises(ValueError, match="Duplicate event_id"):
        ledger.append_event(rows[0])


def test_same_ordered_input_produces_same_hashes_after_reset(tmp_path: Path) -> None:
    csv_path = tmp_path / "events.csv"
    rows = [
        _event("EV00000001"),
        _event("EV00000002", timestamp="2025-01-01 01:00:00"),
        _event("EV00000003", timestamp="2025-01-01 02:00:00"),
    ]
    _write_events_csv(csv_path, rows)
    ledger = _ledger(tmp_path)

    ledger.load_from_csv(csv_path, reset=True)
    first_hashes = _hashes(ledger)
    ledger.load_from_csv(csv_path, reset=True)
    second_hashes = _hashes(ledger)

    assert second_hashes == first_hashes


def test_ground_truth_columns_are_not_stored_in_ledger(tmp_path: Path) -> None:
    csv_path = tmp_path / "events.csv"
    rows = [_event("EV00000001")]
    events = pd.DataFrame(rows)
    events["batch_authenticity"] = "genuine"
    events.to_csv(csv_path, index=False)
    ledger = _ledger(tmp_path)

    ledger.load_from_csv(csv_path, reset=True)

    assert set(ledger.get_all_events().columns) == set(EVENT_FIELDS)
