"""Tests for the Batch Investigation dashboard view."""

from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd
import pytest

from dashboard.views.batch_investigation import (
    FORBIDDEN_COLUMNS,
    assign_risk_band,
    build_investigation_packet,
    calculate_timeline_duration,
    check_forbidden_columns,
    extract_custody_route,
    filter_available_batches,
    load_evidence_json_artifact,
    load_text_artifact,
    move_batch_selection,
    prepare_events_for_batch,
    prepare_inspection_plan,
    select_default_batch,
    sort_source_leads,
    summarize_violations,
    validate_events,
    validate_inspection_plan,
    validate_report_path,
    validate_source_suspects,
)


def _inspection_plan() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "inspection_rank": 3,
                "batch_id": "B003",
                "split": "test",
                "gnn_risk_score": 0.92,
                "gnn_prediction": 1,
                "selected_under_default_budget": True,
            },
            {
                "inspection_rank": 1,
                "batch_id": "B001",
                "split": "train",
                "gnn_risk_score": 0.75,
                "gnn_prediction": 1,
                "selected_under_default_budget": True,
            },
            {
                "inspection_rank": 2,
                "batch_id": "B002",
                "split": "val",
                "gnn_risk_score": 0.55,
                "gnn_prediction": 0,
                "selected_under_default_budget": False,
            },
            {
                "inspection_rank": 4,
                "batch_id": "B004",
                "split": "test",
                "gnn_risk_score": 0.20,
                "gnn_prediction": 0,
                "selected_under_default_budget": False,
            },
        ]
    )


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_id": "E3",
                "batch_id": "B003",
                "event_type": "received",
                "timestamp": "2025-01-03 08:00:00",
                "node_id": "W001",
                "related_node_id": "D001",
                "shipment_id": "S2",
                "scan_count": 1,
                "temperature_c": 21.5,
                "notes": "received",
            },
            {
                "event_id": "E1",
                "batch_id": "B003",
                "event_type": "manufactured",
                "timestamp": "2025-01-01 08:00:00",
                "node_id": "M001",
                "related_node_id": "",
                "shipment_id": "S1",
                "scan_count": 1,
                "temperature_c": 20.0,
                "notes": "start",
            },
            {
                "event_id": "E2",
                "batch_id": "B003",
                "event_type": "dispatched",
                "timestamp": "not-a-timestamp",
                "node_id": "D001",
                "related_node_id": "W001",
                "shipment_id": "S2",
                "scan_count": 1,
                "temperature_c": 20.8,
                "notes": "bad timestamp",
            },
        ]
    )


def _violations() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "violation_id": "V1",
                "batch_id": "B003",
                "node_id": "D001",
                "rule_name": "duplicate_serial_scan",
                "severity": "high",
                "event_id": "E2",
                "related_event_id": "E3",
                "details": "linked events",
            },
            {
                "violation_id": "V2",
                "batch_id": "B003",
                "node_id": "W001",
                "rule_name": "temperature_excursion",
                "severity": "medium",
                "event_id": "E3",
                "related_event_id": "",
                "details": "temperature signal",
            },
        ]
    )


def _source_suspects() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "batch_id": "B003",
                "rank": 2,
                "suspect_node_id": "D002",
                "suspect_role": "distributor",
                "suspect_score": 0.70,
                "on_path": 0,
                "embedding_similarity": 0.5,
                "actor_risk": 0.4,
                "violation_signal": 0.1,
                "path_proximity": 0.2,
                "evidence_summary": "Nearby candidate.",
            },
            {
                "batch_id": "B003",
                "rank": 1,
                "suspect_node_id": "W001",
                "suspect_role": "warehouse",
                "suspect_score": 0.80,
                "on_path": 1,
                "embedding_similarity": 0.8,
                "actor_risk": 0.6,
                "violation_signal": 0.5,
                "path_proximity": 0.9,
                "evidence_summary": "On path candidate.",
            },
        ]
    )


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.00, "Low"),
        (0.3999, "Low"),
        (0.40, "Medium"),
        (0.6999, "Medium"),
        (0.70, "High"),
        (0.8999, "High"),
        (0.90, "Critical"),
        (1.00, "Critical"),
    ],
)
def test_risk_band_boundaries(score: float, expected: str) -> None:
    assert assign_risk_band(score) == expected


def test_inspection_plan_validation() -> None:
    validate_inspection_plan(_inspection_plan())


def test_inspection_plan_validation_rejects_empty_batch_id() -> None:
    df = _inspection_plan()
    df.loc[0, "batch_id"] = ""
    with pytest.raises(ValueError, match="non-empty"):
        validate_inspection_plan(df)


def test_forbidden_column_rejection() -> None:
    df = _inspection_plan()
    df["batch_authenticity"] = "counterfeit"
    with pytest.raises(ValueError, match="forbidden"):
        check_forbidden_columns(df, "inspection plan")


def test_batch_search_filtering() -> None:
    plan = prepare_inspection_plan(_inspection_plan())
    filtered = filter_available_batches(plan, search_text="003")
    assert filtered["batch_id"].tolist() == ["B003"]


def test_split_filtering() -> None:
    plan = prepare_inspection_plan(_inspection_plan())
    filtered = filter_available_batches(plan, split_filter="test")
    assert set(filtered["batch_id"]) == {"B003", "B004"}


def test_risk_band_filtering() -> None:
    plan = prepare_inspection_plan(_inspection_plan())
    filtered = filter_available_batches(plan, risk_bands=["Critical"])
    assert filtered["batch_id"].tolist() == ["B003"]


def test_model_flagged_filtering() -> None:
    plan = prepare_inspection_plan(_inspection_plan())
    filtered = filter_available_batches(plan, inspection_filter="Model flagged only")
    assert set(filtered["batch_id"]) == {"B003", "B001"}


def test_default_budget_filtering() -> None:
    plan = prepare_inspection_plan(_inspection_plan())
    filtered = filter_available_batches(plan, inspection_filter="Selected under default budget")
    assert set(filtered["batch_id"]) == {"B003", "B001"}


def test_highest_risk_default_batch_selection() -> None:
    plan = prepare_inspection_plan(_inspection_plan())
    assert select_default_batch(plan) == "B003"


def test_previous_and_next_batch_navigation() -> None:
    batch_ids = ["B003", "B001", "B002"]
    assert move_batch_selection(batch_ids, "B001", "previous") == "B003"
    assert move_batch_selection(batch_ids, "B001", "next") == "B002"
    assert move_batch_selection(batch_ids, "B003", "previous") == "B003"
    assert move_batch_selection(batch_ids, "B002", "next") == "B002"


def test_event_sorting_by_timestamp() -> None:
    prepared = prepare_events_for_batch(_events(), "B003")
    assert prepared["event_id"].tolist() == ["E1", "E3", "E2"]


def test_malformed_timestamp_handling() -> None:
    warnings = validate_events(_events())
    assert warnings == ["1 event timestamp(s) could not be parsed."]
    prepared = prepare_events_for_batch(_events(), "B003")
    assert prepared["parsed_timestamp"].isna().sum() == 1


def test_timeline_duration_calculation() -> None:
    prepared = prepare_events_for_batch(_events(), "B003")
    duration = calculate_timeline_duration(prepared)
    assert duration == pd.Timedelta(days=2)


def test_custody_route_extraction() -> None:
    prepared = prepare_events_for_batch(_events(), "B003")
    assert extract_custody_route(prepared) == ["M001", "W001", "D001"]


def test_empty_event_handling() -> None:
    prepared = prepare_events_for_batch(_events(), "missing")
    assert prepared.empty
    assert calculate_timeline_duration(prepared) is None
    assert extract_custody_route(prepared) == []


def test_violation_count_by_rule_and_severity() -> None:
    summary = summarize_violations(_violations(), "B003")
    assert summary["total"] == 2
    assert summary["high_severity"] == 1
    assert dict(zip(summary["counts_by_rule"]["rule_name"], summary["counts_by_rule"]["count"])) == {
        "duplicate_serial_scan": 1,
        "temperature_excursion": 1,
    }
    assert dict(zip(summary["counts_by_severity"]["severity"], summary["counts_by_severity"]["count"])) == {
        "high": 1,
        "medium": 1,
    }


def test_source_suspect_ordering() -> None:
    validate_source_suspects(_source_suspects())
    ordered = sort_source_leads(_source_suspects(), "B003")
    assert ordered["suspect_node_id"].tolist() == ["W001", "D002"]


def test_source_suspects_reject_true_source_fields() -> None:
    suspects = _source_suspects()
    suspects["is_true_source"] = [True, False]
    with pytest.raises(ValueError, match="forbidden"):
        validate_source_suspects(suspects)


def test_investigation_packet_excludes_forbidden_fields() -> None:
    plan = prepare_inspection_plan(_inspection_plan())
    selected = plan.iloc[0].to_dict()
    events = prepare_events_for_batch(_events(), "B003")
    violations = _violations().copy()
    violations["attack_types"] = "tamper"
    suspects = sort_source_leads(_source_suspects(), "B003")
    packet = build_investigation_packet(
        selected,
        {"Drug ID": "DRUG001"},
        events,
        violations,
        suspects,
        {"report_path": "results/reports/B003_investigation.md"},
        3,
    )
    packet_text = str(packet)
    for forbidden in FORBIDDEN_COLUMNS:
        assert forbidden not in packet_text


def test_missing_report_handling(tmp_path: Path) -> None:
    reports = tmp_path / "results" / "reports"
    reports.mkdir(parents=True)
    resolved = validate_report_path("results/reports/missing.md", tmp_path)
    assert resolved == reports / "missing.md"
    loaded = load_text_artifact("results/reports/missing.md", tmp_path)
    assert loaded["exists"] is False


def test_malformed_evidence_json_handling(tmp_path: Path) -> None:
    reports = tmp_path / "results" / "reports"
    reports.mkdir(parents=True)
    evidence = reports / "B003_evidence.json"
    evidence.write_text("{bad json", encoding="utf-8")
    loaded = load_evidence_json_artifact("results/reports/B003_evidence.json", tmp_path)
    assert loaded["exists"] is True
    assert "Malformed evidence JSON" in loaded["error"]


def test_report_path_validation_rejects_outside_reports(tmp_path: Path) -> None:
    outside = tmp_path / "data" / "x.md"
    outside.parent.mkdir()
    outside.write_text("x", encoding="utf-8")
    assert validate_report_path("data/x.md", tmp_path) is None


def test_app_navigation_imports_batch_investigation_renderer() -> None:
    app = importlib.import_module("dashboard.app")
    assert app.render_batch_investigation.__module__ == "dashboard.views.batch_investigation"

