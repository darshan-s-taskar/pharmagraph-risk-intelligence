"""Tests for synthetic batch and normal journey generation."""

import pandas as pd
import pytest

from src.config import load_config
from src.generator.journeys import generate_batches, generate_events
from src.generator.topology import generate_topology


LEAKAGE_COLUMNS = {
    "node_risk_label",
    "edge_risk_label",
    "batch_authenticity",
    "true_source_node_id",
    "compromised",
    "is_counterfeit",
    "inspection_priority",
}

REQUIRED_EVENT_TYPES = {"manufactured", "dispatched", "received", "dispensed"}


@pytest.fixture(scope="module")
def generated_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config = load_config()
    nodes, edges = generate_topology(config)
    batches = generate_batches(nodes, config)
    events = generate_events(batches, nodes, edges, config)
    return nodes, batches, events


def test_batches_have_expected_count_and_unique_identifiers(
    generated_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    _, batches, _ = generated_data
    config = load_config()

    assert len(batches) == config["generator"]["num_batches"]
    assert batches["batch_id"].is_unique
    assert batches["serialization_id"].is_unique


def test_batches_use_valid_manufacturers_and_expiry_dates(
    generated_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    nodes, batches, _ = generated_data
    manufacturer_ids = set(nodes.loc[nodes["role"] == "manufacturer", "node_id"])

    assert set(batches["declared_manufacturer"]).issubset(manufacturer_ids)
    assert (
        pd.to_datetime(batches["expiry_date"])
        > pd.to_datetime(batches["manufacturing_date"])
    ).all()


def test_events_use_valid_batches_and_nodes(
    generated_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    nodes, batches, events = generated_data

    assert set(events["batch_id"]).issubset(set(batches["batch_id"]))
    assert set(events["node_id"]).issubset(set(nodes["node_id"]))


def test_each_batch_has_required_events_and_increasing_timestamps(
    generated_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    _, batches, events = generated_data

    for batch_id in batches["batch_id"]:
        batch_events = events.loc[events["batch_id"] == batch_id]
        assert REQUIRED_EVENT_TYPES.issubset(set(batch_events["event_type"]))
        assert pd.to_datetime(batch_events["timestamp"]).is_monotonic_increasing


def test_each_batch_starts_at_declared_manufacturer_and_ends_at_pharmacy(
    generated_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    nodes, batches, events = generated_data
    batch_manufacturers = batches.set_index("batch_id")["declared_manufacturer"]
    node_roles = nodes.set_index("node_id")["role"]

    for batch_id, declared_manufacturer in batch_manufacturers.items():
        batch_events = events.loc[events["batch_id"] == batch_id].copy()
        batch_events["timestamp"] = pd.to_datetime(batch_events["timestamp"])
        batch_events = batch_events.sort_values("timestamp")

        first_event = batch_events.iloc[0]
        last_event = batch_events.iloc[-1]

        assert first_event["event_type"] == "manufactured"
        assert first_event["node_id"] == declared_manufacturer
        assert last_event["event_type"] == "dispensed"
        assert node_roles[last_event["node_id"]] == "pharmacy"


def test_journeys_have_no_label_leakage_columns(
    generated_data: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    _, batches, events = generated_data

    assert LEAKAGE_COLUMNS.isdisjoint(batches.columns)
    assert LEAKAGE_COLUMNS.isdisjoint(events.columns)
