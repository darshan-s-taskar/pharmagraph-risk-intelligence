"""SQLite append-only event ledger with SHA-256 hash chaining."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd


EVENT_FIELDS = [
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

REQUIRED_EVENT_FIELDS = {"event_id", "batch_id", "event_type", "timestamp", "node_id"}


class EventLedger:
    """Tamper-evident append-only event ledger backed by SQLite."""

    def __init__(
        self,
        db_path: str | Path,
        genesis_hash: str = "0" * 64,
    ) -> None:
        self.db_path = Path(db_path)
        self.genesis_hash = genesis_hash

    def initialize(self) -> None:
        """Create the ledger table if it does not exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS ledger_events (
                    ledger_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE NOT NULL,
                    batch_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    related_node_id TEXT,
                    shipment_id TEXT,
                    scan_count INTEGER,
                    temperature_c REAL,
                    notes TEXT,
                    previous_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
                """
            )

    def clear(self) -> None:
        """Remove ledger rows for a clean reload."""
        self.initialize()
        with sqlite3.connect(self.db_path) as connection:
            connection.execute("DELETE FROM ledger_events")
            connection.execute(
                "DELETE FROM sqlite_sequence WHERE name = ?",
                ("ledger_events",),
            )

    def append_event(self, event: Mapping[str, Any]) -> str:
        """Append one event and return its record hash."""
        self.initialize()
        event_data = _canonical_event(event)
        _validate_required_fields(event_data)

        with sqlite3.connect(self.db_path) as connection:
            previous_hash = _latest_hash(connection, self.genesis_hash)
            record_hash = compute_record_hash(event_data, previous_hash)
            _insert_event(connection, event_data, previous_hash, record_hash)
        return record_hash

    def load_from_csv(self, events_csv: str | Path, reset: bool = True) -> int:
        """Load events from a CSV in row order and return the inserted count."""
        events_path = Path(events_csv)
        events_df = pd.read_csv(events_path)
        missing = [field for field in EVENT_FIELDS if field not in events_df.columns]
        if missing:
            raise ValueError(f"Events CSV missing required columns: {missing}")

        if reset:
            self.clear()
        else:
            self.initialize()

        with sqlite3.connect(self.db_path) as connection:
            previous_hash = _latest_hash(connection, self.genesis_hash)
            count = 0
            for event in events_df[EVENT_FIELDS].to_dict("records"):
                event_data = _canonical_event(event)
                _validate_required_fields(event_data)
                record_hash = compute_record_hash(event_data, previous_hash)
                _insert_event(connection, event_data, previous_hash, record_hash)
                previous_hash = record_hash
                count += 1
            return count

    def verify_chain(self) -> bool:
        """Return True only when all stored hashes and links are valid."""
        self.initialize()
        with sqlite3.connect(self.db_path) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM ledger_events ORDER BY ledger_id"
            ).fetchall()

        previous_hash = self.genesis_hash
        for row in rows:
            if row["previous_hash"] != previous_hash:
                return False
            event_data = {field: row[field] for field in EVENT_FIELDS}
            expected_hash = compute_record_hash(event_data, row["previous_hash"])
            if row["record_hash"] != expected_hash:
                return False
            previous_hash = row["record_hash"]
        return True

    def get_batch_history(self, batch_id: str) -> pd.DataFrame:
        """Return ledger events for one batch in ledger order."""
        self.initialize()
        with sqlite3.connect(self.db_path) as connection:
            return pd.read_sql_query(
                f"""
                SELECT {", ".join(EVENT_FIELDS)}
                FROM ledger_events
                WHERE batch_id = ?
                ORDER BY ledger_id
                """,
                connection,
                params=(batch_id,),
            )

    def get_all_events(self) -> pd.DataFrame:
        """Return all operational ledger events in ledger order."""
        self.initialize()
        with sqlite3.connect(self.db_path) as connection:
            return pd.read_sql_query(
                f"""
                SELECT {", ".join(EVENT_FIELDS)}
                FROM ledger_events
                ORDER BY ledger_id
                """,
                connection,
            )


def compute_record_hash(event: Mapping[str, Any], previous_hash: str) -> str:
    """Compute the deterministic record hash for an event and previous hash."""
    canonical = json.dumps(
        _canonical_event(event),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(f"{canonical}{previous_hash}".encode("utf-8")).hexdigest()


def _latest_hash(connection: sqlite3.Connection, genesis_hash: str) -> str:
    row = connection.execute(
        """
        SELECT record_hash
        FROM ledger_events
        ORDER BY ledger_id DESC
        LIMIT 1
        """
    ).fetchone()
    return genesis_hash if row is None else str(row[0])


def _insert_event(
    connection: sqlite3.Connection,
    event_data: Mapping[str, Any],
    previous_hash: str,
    record_hash: str,
) -> None:
    values = [event_data[field] for field in EVENT_FIELDS]
    try:
        connection.execute(
            f"""
            INSERT INTO ledger_events (
                {", ".join(EVENT_FIELDS)},
                previous_hash,
                record_hash
            )
            VALUES ({", ".join(["?"] * (len(EVENT_FIELDS) + 2))})
            """,
            [*values, previous_hash, record_hash],
        )
    except sqlite3.IntegrityError as exc:
        raise ValueError(
            f"Duplicate event_id rejected: {event_data['event_id']}"
        ) from exc


def _validate_required_fields(event_data: Mapping[str, Any]) -> None:
    missing = [
        field for field in REQUIRED_EVENT_FIELDS if event_data.get(field) in (None, "")
    ]
    if missing:
        raise ValueError(f"Event is missing required fields: {missing}")


def _canonical_event(event: Mapping[str, Any]) -> dict[str, Any]:
    return {field: _normalize_value(event.get(field)) for field in EVENT_FIELDS}


def _normalize_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value
