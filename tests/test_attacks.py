"""Tests for Day 5 integrity attack injection."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.config import load_config
from src.generator.attacks import LEAKAGE_COLUMNS, _rate_count, inject_attacks
from src.generator.journeys import generate_batches, generate_events
from src.generator.run import run_pipeline
from src.generator.topology import generate_topology


FORBIDDEN_NOTE_WORDS = re.compile(
    r"counterfeit|fraud|collusion|compromised|malicious|attack",
    re.IGNORECASE,
)


def _small_config() -> dict[str, Any]:
    config = copy.deepcopy(load_config())
    config["project"]["seed"] = 123
    config["generator"]["num_manufacturers"] = 3
    config["generator"]["num_distributors"] = 5
    config["generator"]["num_warehouses"] = 5
    config["generator"]["num_pharmacies"] = 12
    config["generator"]["num_batches"] = 40
    config["generator"]["connection_density"] = 0.7
    config["attacks"]["compromised_node_rate"] = 0.4
    config["attacks"]["counterfeit_batch_rate"] = 0.3
    config["attacks"]["duplicate_scan_rate"] = 0.25
    config["attacks"]["custody_break_rate"] = 0.2
    config["attacks"]["route_deviation_rate"] = 0.2
    config["attacks"]["collusion_rate"] = 0.15
    config["attacks"]["noise_rate"] = 0.2
    config["attacks"]["collusion_min_shared_batches"] = 3
    return config


@pytest.fixture(scope="module")
def attack_fixture() -> dict[str, Any]:
    config = _small_config()
    nodes, edges = generate_topology(config)
    batches = generate_batches(nodes, config)
    events = generate_events(batches, nodes, edges, config)
    original_nodes = nodes.copy(deep=True)
    original_edges = edges.copy(deep=True)
    original_batches = batches.copy(deep=True)
    original_events = events.copy(deep=True)
    outputs = inject_attacks(nodes, edges, batches, events, config)
    return {
        "config": config,
        "nodes": nodes,
        "edges": edges,
        "batches": batches,
        "events": events,
        "original_nodes": original_nodes,
        "original_edges": original_edges,
        "original_batches": original_batches,
        "original_events": original_events,
        "attacked_batches": outputs[0],
        "attacked_events": outputs[1],
        "labels_nodes": outputs[2],
        "labels_batches": outputs[3],
        "labels_edges": outputs[4],
        "attack_manifest": outputs[5],
    }


def test_attack_injection_preserves_batch_count_and_does_not_mutate_inputs(
    attack_fixture: dict[str, Any],
) -> None:
    config = attack_fixture["config"]

    assert len(attack_fixture["attacked_batches"]) == config["generator"]["num_batches"]
    pd.testing.assert_frame_equal(
        attack_fixture["nodes"],
        attack_fixture["original_nodes"],
    )
    pd.testing.assert_frame_equal(
        attack_fixture["edges"],
        attack_fixture["original_edges"],
    )
    pd.testing.assert_frame_equal(
        attack_fixture["batches"],
        attack_fixture["original_batches"],
    )
    pd.testing.assert_frame_equal(
        attack_fixture["events"],
        attack_fixture["original_events"],
    )


def test_label_files_have_one_row_per_raw_entity_and_binary_labels(
    attack_fixture: dict[str, Any],
) -> None:
    labels_nodes = attack_fixture["labels_nodes"]
    labels_batches = attack_fixture["labels_batches"]
    labels_edges = attack_fixture["labels_edges"]

    assert len(labels_nodes) == len(attack_fixture["nodes"])
    assert len(labels_batches) == len(attack_fixture["attacked_batches"])
    assert len(labels_edges) == len(attack_fixture["edges"])
    assert set(labels_nodes["node_risk_label"]).issubset({0, 1})
    assert set(labels_edges["edge_risk_label"]).issubset({0, 1})
    assert set(labels_batches["batch_authenticity"]).issubset(
        {"genuine", "counterfeit"}
    )


def test_batch_labels_have_valid_true_sources(
    attack_fixture: dict[str, Any],
) -> None:
    nodes = attack_fixture["nodes"]
    events = attack_fixture["attacked_events"]
    labels_batches = attack_fixture["labels_batches"]
    node_roles = nodes.set_index("node_id")["role"].to_dict()
    node_ids = set(nodes["node_id"])

    counterfeit_labels = labels_batches.loc[
        labels_batches["batch_authenticity"] == "counterfeit"
    ]
    genuine_labels = labels_batches.loc[
        labels_batches["batch_authenticity"] == "genuine"
    ]

    assert (counterfeit_labels["true_source_node_id"] != "").all()
    assert (genuine_labels["true_source_node_id"] == "").all()

    for label in counterfeit_labels.to_dict("records"):
        true_source = label["true_source_node_id"]
        batch_events = events.loc[events["batch_id"] == label["batch_id"]]
        assert true_source in node_ids
        assert node_roles[true_source] in {"distributor", "warehouse"}
        assert true_source in set(batch_events["node_id"])


def test_configured_attack_counts_and_enabled_manifest_types(
    attack_fixture: dict[str, Any],
) -> None:
    config = attack_fixture["config"]
    nodes = attack_fixture["nodes"]
    labels_nodes = attack_fixture["labels_nodes"]
    labels_batches = attack_fixture["labels_batches"]
    manifest = attack_fixture["attack_manifest"]

    eligible_nodes = nodes.loc[
        nodes["role"].isin(["distributor", "warehouse"]),
        "node_id",
    ]
    expected_node_count = _rate_count(
        len(eligible_nodes),
        config["attacks"]["compromised_node_rate"],
    )
    expected_counterfeit_count = _rate_count(
        len(labels_batches),
        config["attacks"]["counterfeit_batch_rate"],
    )

    assert labels_nodes["node_risk_label"].sum() >= expected_node_count
    assert labels_nodes["node_risk_label"].sum() <= expected_node_count + 2
    assert (
        labels_batches["batch_authenticity"].eq("counterfeit").sum()
        == expected_counterfeit_count
    )
    assert {
        "counterfeit_source",
        "duplicate_scan",
        "custody_break",
        "route_deviation",
        "collusion",
        "benign_noise",
    }.issubset(set(manifest["attack_type"]))


def test_cloned_serials_and_event_integrity(
    attack_fixture: dict[str, Any],
) -> None:
    nodes = attack_fixture["nodes"]
    batches = attack_fixture["attacked_batches"]
    events = attack_fixture["attacked_events"]
    node_ids = set(nodes["node_id"])
    related_nodes = set(events.loc[events["related_node_id"] != "", "related_node_id"])

    assert batches["serialization_id"].duplicated().any()
    assert events["event_id"].is_unique
    assert set(events["batch_id"]).issubset(set(batches["batch_id"]))
    assert set(events["node_id"]).issubset(node_ids)
    assert related_nodes.issubset(node_ids)


def test_route_deviation_paths_use_valid_topology_edges(
    attack_fixture: dict[str, Any],
) -> None:
    edges = attack_fixture["edges"]
    manifest = attack_fixture["attack_manifest"]
    edge_pairs = set(zip(edges["source"], edges["target"]))
    route_rows = manifest.loc[manifest["attack_type"] == "route_deviation"]

    assert not route_rows.empty
    for details in route_rows["details"]:
        modified_path = json.loads(details)["modified_path"]
        assert all(
            (source, target) in edge_pairs
            for source, target in zip(modified_path[:-1], modified_path[1:])
        )


def test_collusion_reuses_same_risky_pair_for_multiple_batches(
    attack_fixture: dict[str, Any],
) -> None:
    config = attack_fixture["config"]
    manifest = attack_fixture["attack_manifest"]
    labels_edges = attack_fixture["labels_edges"]
    collusion_rows = manifest.loc[manifest["attack_type"] == "collusion"]

    pair_counts = collusion_rows.groupby(["source", "target"])["batch_id"].nunique()
    assert (pair_counts >= config["attacks"]["collusion_min_shared_batches"]).any()

    risky_pairs = set(
        zip(
            labels_edges.loc[labels_edges["edge_risk_label"] == 1, "source"],
            labels_edges.loc[labels_edges["edge_risk_label"] == 1, "target"],
        )
    )
    assert any(pair in risky_pairs for pair in pair_counts.index)


def test_benign_noise_batches_remain_genuine(
    attack_fixture: dict[str, Any],
) -> None:
    manifest = attack_fixture["attack_manifest"]
    labels_batches = attack_fixture["labels_batches"].set_index("batch_id")
    benign_batch_ids = manifest.loc[
        manifest["attack_type"] == "benign_noise",
        "batch_id",
    ]

    assert not benign_batch_ids.empty
    assert (
        labels_batches.loc[benign_batch_ids, "batch_authenticity"] == "genuine"
    ).all()


def test_raw_outputs_have_no_label_columns_or_note_leakage(
    attack_fixture: dict[str, Any],
) -> None:
    raw_frames = [
        attack_fixture["nodes"],
        attack_fixture["attacked_batches"],
        attack_fixture["attacked_events"],
    ]

    for frame in raw_frames:
        assert LEAKAGE_COLUMNS.isdisjoint(frame.columns)

    raw_notes = " ".join(attack_fixture["attacked_events"]["notes"].astype(str))
    assert FORBIDDEN_NOTE_WORDS.search(raw_notes) is None


def test_same_seed_produces_identical_outputs(attack_fixture: dict[str, Any]) -> None:
    config = attack_fixture["config"]
    first = inject_attacks(
        attack_fixture["nodes"],
        attack_fixture["edges"],
        attack_fixture["batches"],
        attack_fixture["events"],
        config,
    )
    second = inject_attacks(
        attack_fixture["nodes"],
        attack_fixture["edges"],
        attack_fixture["batches"],
        attack_fixture["events"],
        config,
    )

    for first_df, second_df in zip(first, second):
        pd.testing.assert_frame_equal(
            first_df.reset_index(drop=True),
            second_df.reset_index(drop=True),
        )


def test_complete_generator_twice_does_not_accumulate_attacks(
    tmp_path: Path,
) -> None:
    config = _small_config()
    config["paths"]["data_dir"] = str(tmp_path)

    first_outputs = run_pipeline(config)
    first_counts = first_outputs["attack_manifest"]["attack_type"].value_counts()
    second_outputs = run_pipeline(config)
    second_counts = second_outputs["attack_manifest"]["attack_type"].value_counts()
    saved_manifest = pd.read_csv(tmp_path / "attack_manifest.csv")

    pd.testing.assert_series_equal(first_counts.sort_index(), second_counts.sort_index())
    assert len(saved_manifest) == len(second_outputs["attack_manifest"])


@pytest.fixture(scope="module")
def default_attack_fixture() -> dict[str, Any]:
    config = load_config()
    nodes, edges = generate_topology(config)
    batches = generate_batches(nodes, config)
    events = generate_events(batches, nodes, edges, config)
    outputs = inject_attacks(nodes, edges, batches, events, config)
    return {
        "config": config,
        "nodes": nodes,
        "edges": edges,
        "batches": batches,
        "events": events,
        "attacked_batches": outputs[0],
        "attacked_events": outputs[1],
        "labels_batches": outputs[3],
        "attack_manifest": outputs[5],
    }


def test_default_event_count_overlap_audit_conditions(
    default_attack_fixture: dict[str, Any],
) -> None:
    labels = default_attack_fixture["labels_batches"]
    event_counts = (
        default_attack_fixture["attacked_events"]
        .groupby("batch_id")
        .size()
        .rename("event_count")
    )
    audit = labels.merge(
        event_counts,
        left_on="batch_id",
        right_index=True,
        validate="one_to_one",
    )
    counterfeit_counts = audit.loc[
        audit["batch_authenticity"] == "counterfeit",
        "event_count",
    ].astype(int)
    genuine_counts = audit.loc[
        audit["batch_authenticity"] == "genuine",
        "event_count",
    ].astype(int)

    genuine_values = set(genuine_counts)
    assert counterfeit_counts.nunique() >= 3
    assert genuine_counts.nunique() >= 3
    assert set(counterfeit_counts).intersection(genuine_values)
    assert counterfeit_counts.isin(genuine_values).mean() >= 0.8

    y_true = audit["batch_authenticity"].map({"genuine": 0, "counterfeit": 1})
    for threshold in sorted(audit["event_count"].unique()):
        assert not (audit["event_count"].le(threshold).astype(int).equals(y_true))
        assert not (audit["event_count"].ge(threshold).astype(int).equals(y_true))


def test_default_subtle_counterfeits_preserve_event_count(
    default_attack_fixture: dict[str, Any],
) -> None:
    config = default_attack_fixture["config"]
    labels = default_attack_fixture["labels_batches"]
    original_counts = default_attack_fixture["events"].groupby("batch_id").size()
    attacked_counts = default_attack_fixture["attacked_events"].groupby("batch_id").size()
    genuine_counts = attacked_counts.loc[
        labels.loc[labels["batch_authenticity"] == "genuine", "batch_id"]
    ]

    subtle = labels.loc[
        (labels["batch_authenticity"] == "counterfeit")
        & ~labels["attack_types"].str.contains(
            "custody_break|route_deviation|duplicate_scan",
            regex=True,
        )
    ]

    assert len(subtle) >= int(config["attacks"]["subtle_counterfeit_min_count"])
    assert (
        attacked_counts.loc[subtle["batch_id"]]
        == original_counts.loc[subtle["batch_id"]]
    ).all()
    assert attacked_counts.loc[subtle["batch_id"]].isin(set(genuine_counts)).all()


def test_default_genuine_hard_negatives_are_distributed(
    default_attack_fixture: dict[str, Any],
) -> None:
    config = default_attack_fixture["config"]
    labels = default_attack_fixture["labels_batches"].set_index("batch_id")
    manifest = default_attack_fixture["attack_manifest"]
    genuine_manifest = manifest.loc[
        manifest["batch_id"].isin(
            labels.index[labels["batch_authenticity"] == "genuine"]
        )
    ]
    hard_negative_ids = set(genuine_manifest["batch_id"])
    irregularity_types = {
        json.loads(details).get("irregularity_type")
        for details in genuine_manifest["details"]
    }

    assert len(hard_negative_ids) >= int(
        config["attacks"]["genuine_hard_negative_min_count"]
    )
    assert {
        "optional_extra_inspection",
        "same_region_verification_rescan",
        "moderate_delay",
        "valid_alternate_route",
        "benign_administrative_missing_handover",
        "serialization_correction_reissue",
    }.issubset(irregularity_types)
    assert (
        labels.loc[list(hard_negative_ids), "batch_authenticity"] == "genuine"
    ).all()


def test_default_manifest_preserves_configured_attack_counts(
    default_attack_fixture: dict[str, Any],
) -> None:
    config = default_attack_fixture["config"]
    manifest_counts = default_attack_fixture["attack_manifest"][
        "attack_type"
    ].value_counts()
    total_batches = int(config["generator"]["num_batches"])

    assert manifest_counts["counterfeit_source"] == _rate_count(
        total_batches,
        float(config["attacks"]["counterfeit_batch_rate"]),
    )
    assert manifest_counts["duplicate_scan"] == _rate_count(
        total_batches,
        float(config["attacks"]["duplicate_scan_rate"]),
    )
    assert manifest_counts["custody_break"] == _rate_count(
        total_batches,
        float(config["attacks"]["custody_break_rate"]),
    )
    assert manifest_counts["route_deviation"] == _rate_count(
        total_batches,
        float(config["attacks"]["route_deviation_rate"]),
    )
    assert manifest_counts["collusion"] == _rate_count(
        total_batches,
        float(config["attacks"]["collusion_rate"]),
    )
    assert manifest_counts["benign_noise"] == _rate_count(
        total_batches,
        float(config["attacks"]["noise_rate"]),
    )


def test_default_true_sources_timestamps_and_pharmacy_endings(
    default_attack_fixture: dict[str, Any],
) -> None:
    nodes = default_attack_fixture["nodes"]
    events = default_attack_fixture["attacked_events"]
    labels = default_attack_fixture["labels_batches"]
    node_roles = nodes.set_index("node_id")["role"].to_dict()

    for label in labels.loc[
        labels["batch_authenticity"] == "counterfeit"
    ].to_dict("records"):
        batch_events = events.loc[events["batch_id"] == label["batch_id"]]
        assert label["true_source_node_id"] in set(batch_events["node_id"])

    for batch_id, batch_events in events.groupby("batch_id"):
        ordered = batch_events.copy()
        ordered["timestamp"] = pd.to_datetime(ordered["timestamp"])
        ordered = ordered.sort_values("timestamp")
        assert ordered["timestamp"].is_monotonic_increasing
        assert ordered.iloc[-1]["event_type"] == "dispensed"
        assert node_roles[ordered.iloc[-1]["node_id"]] == "pharmacy"
