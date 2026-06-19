"""Tests for the Source Localization dashboard view."""

from __future__ import annotations

import importlib

import pandas as pd
import pytest

from dashboard.views.source_localization import (
    FORBIDDEN_COLUMNS,
    aggregate_nodes,
    aggregate_roles,
    build_node_packet,
    build_proposed_vs_random_df,
    check_forbidden_columns,
    collect_unique_evidence_summaries,
    detect_node_route_position,
    extract_custody_route,
    extract_improvement_metrics,
    extract_random_metrics,
    extract_test_metrics,
    filter_source_leads,
    format_metric,
    normalize_on_path,
    prepare_source_suspects,
    safe_export_source_leads,
    select_default_node,
    sort_linked_batches,
    source_data_empty,
    summarize_candidate_components,
    validate_localization_summary,
    validate_source_suspects,
)


def _localization_summary() -> dict:
    return {
        "selected_profile": {"name": "balanced"},
        "test_metrics": {
            "candidate_coverage": 1.0,
            "top1_accuracy": 0.65,
            "top3_accuracy": 0.95,
            "top5_accuracy": 1.0,
            "mean_reciprocal_rank": 0.8042,
            "mean_candidate_count": 13.15,
        },
        "random_expected_baseline": {
            "random_top1_accuracy": 0.0761,
            "random_top3_accuracy": 0.2283,
            "random_top5_accuracy": 0.3805,
            "random_mrr": 0.2428,
        },
        "improvement_over_random": {
            "localizer_minus_random_top1": 0.5739,
            "localizer_minus_random_top3": 0.7217,
            "localizer_minus_random_top5": 0.6195,
            "localizer_minus_random_mrr": 0.5614,
        },
    }


def _source_suspects() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "batch_id": "B001",
                "batch_risk_score": 0.9,
                "rank": 1,
                "suspect_node_id": "W001",
                "suspect_role": "warehouse",
                "suspect_score": 0.80,
                "on_path": 1,
                "embedding_similarity": 0.8,
                "actor_risk": 0.6,
                "violation_signal": 0.3,
                "path_proximity": 0.9,
                "evidence_summary": "On batch path; high embedding similarity.",
            },
            {
                "batch_id": "B002",
                "batch_risk_score": 0.8,
                "rank": 2,
                "suspect_node_id": "W001",
                "suspect_role": "warehouse",
                "suspect_score": 0.70,
                "on_path": "false",
                "embedding_similarity": 0.7,
                "actor_risk": 0.4,
                "violation_signal": 0.1,
                "path_proximity": 0.2,
                "evidence_summary": "Nearby upstream candidate.",
            },
            {
                "batch_id": "B003",
                "batch_risk_score": 0.7,
                "rank": 1,
                "suspect_node_id": "D001",
                "suspect_role": "distributor",
                "suspect_score": 0.90,
                "on_path": True,
                "embedding_similarity": 0.9,
                "actor_risk": 0.5,
                "violation_signal": 0.4,
                "path_proximity": 0.8,
                "evidence_summary": "On batch path; high embedding similarity.",
            },
            {
                "batch_id": "B004",
                "batch_risk_score": 0.6,
                "rank": 3,
                "suspect_node_id": "D001",
                "suspect_role": "distributor",
                "suspect_score": 0.60,
                "on_path": False,
                "embedding_similarity": 0.6,
                "actor_risk": 0.3,
                "violation_signal": 0.0,
                "path_proximity": 0.1,
                "evidence_summary": "Nearby upstream candidate.",
            },
        ]
    )


def _events() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"batch_id": "B001", "event_id": "E2", "timestamp": "2025-01-02", "node_id": "W001"},
            {"batch_id": "B001", "event_id": "E1", "timestamp": "2025-01-01", "node_id": "M001"},
            {"batch_id": "B001", "event_id": "E3", "timestamp": "2025-01-03", "node_id": "P001"},
        ]
    )


def test_localization_json_validation() -> None:
    assert validate_localization_summary(_localization_summary()) == []


def test_missing_localization_section_handling() -> None:
    summary = _localization_summary()
    del summary["test_metrics"]
    assert validate_localization_summary(summary) == ["test_metrics"]


def test_test_metric_extraction() -> None:
    metrics = extract_test_metrics(_localization_summary())
    assert metrics["top1_accuracy"] == 0.65
    assert metrics["mean_candidate_count"] == 13.15


def test_random_baseline_metric_extraction() -> None:
    metrics = extract_random_metrics(_localization_summary())
    assert metrics["top3_accuracy"] == 0.2283
    assert metrics["mean_reciprocal_rank"] == 0.2428


def test_improvement_metric_extraction() -> None:
    metrics = extract_improvement_metrics(_localization_summary())
    assert metrics["top5_accuracy"] == 0.6195


def test_proposed_vs_random_dataframe() -> None:
    df = build_proposed_vs_random_df(_localization_summary())
    assert set(df["method"]) == {"Proposed Localizer", "Expected Random Ranking"}
    assert set(df["metric"]) == {"Top-1", "Top-3", "Top-5", "MRR"}


def test_forbidden_column_rejection() -> None:
    df = _source_suspects()
    df["true_source_node_id"] = "D001"
    with pytest.raises(ValueError, match="forbidden"):
        check_forbidden_columns(df, "source suspects")


def test_source_suspect_required_column_validation() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_source_suspects(_source_suspects().drop(columns=["suspect_score"]))


def test_invalid_suspect_score_rejection() -> None:
    df = _source_suspects()
    df.loc[0, "suspect_score"] = 1.5
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate_source_suspects(df)


def test_invalid_rank_rejection() -> None:
    df = _source_suspects()
    df.loc[0, "rank"] = 0
    with pytest.raises(ValueError, match="positive numeric"):
        validate_source_suspects(df)


@pytest.mark.parametrize("value", [1, "1", "true", "yes", True, "on path"])
def test_on_path_boolean_conversion_true(value) -> None:
    assert normalize_on_path(value) is True


@pytest.mark.parametrize("value", [0, "0", "false", "no", False])
def test_on_path_boolean_conversion_false(value) -> None:
    assert normalize_on_path(value) is False


def test_batch_filtering() -> None:
    df = prepare_source_suspects(_source_suspects())
    filtered = filter_source_leads(df, batch_search="B001")
    assert filtered["batch_id"].tolist() == ["B001"]


def test_node_filtering() -> None:
    df = prepare_source_suspects(_source_suspects())
    filtered = filter_source_leads(df, node_search="W001")
    assert set(filtered["suspect_node_id"]) == {"W001"}


def test_role_filtering() -> None:
    df = prepare_source_suspects(_source_suspects())
    filtered = filter_source_leads(df, roles=["warehouse"])
    assert set(filtered["suspect_role"]) == {"warehouse"}


def test_minimum_score_filtering() -> None:
    df = prepare_source_suspects(_source_suspects())
    filtered = filter_source_leads(df, min_score=0.8)
    assert set(filtered["batch_id"]) == {"B001", "B003"}


def test_maximum_rank_filtering() -> None:
    df = prepare_source_suspects(_source_suspects())
    filtered = filter_source_leads(df, max_rank=1)
    assert set(filtered["rank"]) == {1}


def test_on_path_filtering() -> None:
    df = prepare_source_suspects(_source_suspects())
    filtered = filter_source_leads(df, on_path_filter="On observed custody path")
    assert filtered["on_path"].all()


def test_empty_filter_result() -> None:
    df = prepare_source_suspects(_source_suspects())
    filtered = filter_source_leads(df, node_search="missing")
    assert filtered.empty
    assert source_data_empty(filtered)


def test_node_aggregation() -> None:
    df = prepare_source_suspects(_source_suspects())
    node_df = aggregate_nodes(df)
    w001 = node_df[node_df["suspect_node_id"] == "W001"].iloc[0]
    assert w001["linked_batches"] == 2
    assert w001["minimum_rank"] == 1
    assert round(w001["mean_suspect_score"], 4) == 0.75
    assert round(w001["on_path_share"], 4) == 0.5


def test_role_aggregation() -> None:
    df = prepare_source_suspects(_source_suspects())
    role_df = aggregate_roles(df)
    assert set(role_df["suspect_role"]) == {"warehouse", "distributor"}
    assert role_df["candidate_records"].sum() == 4


def test_deterministic_node_selection() -> None:
    df = prepare_source_suspects(_source_suspects())
    node_df = aggregate_nodes(df)
    assert select_default_node(node_df) == "D001"


def test_linked_batch_sorting() -> None:
    df = prepare_source_suspects(_source_suspects())
    linked = sort_linked_batches(df, "W001")
    assert linked["batch_id"].tolist() == ["B001", "B002"]


def test_candidate_component_summarization() -> None:
    df = prepare_source_suspects(_source_suspects())
    linked = sort_linked_batches(df, "W001")
    summary = summarize_candidate_components(linked)
    assert {"Mean", "Median", "Maximum"}.issubset(set(summary["statistic"]))
    assert "Embedding similarity" in set(summary["component"])


def test_route_extraction() -> None:
    route = extract_custody_route(_events(), "B001")
    assert route == ["M001", "W001", "P001"]


def test_selected_node_route_detection() -> None:
    route = ["M001", "W001", "P001"]
    assert detect_node_route_position(route, "W001") == {"on_route": True, "first_index": 2}


def test_selected_node_not_on_route_handling() -> None:
    route = ["M001", "W001", "P001"]
    assert detect_node_route_position(route, "D999") == {"on_route": False, "first_index": None}


def test_duplicate_evidence_summary_removal() -> None:
    df = prepare_source_suspects(_source_suspects())
    summaries = collect_unique_evidence_summaries(df)
    assert summaries["on_path"].count("On batch path; high embedding similarity.") == 1
    assert summaries["off_path"].count("Nearby upstream candidate.") == 1


def test_csv_export_excludes_forbidden_fields() -> None:
    df = prepare_source_suspects(_source_suspects())
    export = safe_export_source_leads(df)
    assert not FORBIDDEN_COLUMNS.intersection(export.columns)


def test_json_packet_excludes_forbidden_fields() -> None:
    df = prepare_source_suspects(_source_suspects())
    node_df = aggregate_nodes(df)
    linked = sort_linked_batches(df, "W001")
    packet = build_node_packet(
        "W001",
        {"node_id": "W001", "role": "warehouse", "node_risk_label": "secret"},
        node_df[node_df["suspect_node_id"] == "W001"].iloc[0].to_dict(),
        linked,
        summarize_candidate_components(linked),
        {"route": ["M001", "W001"], "on_route": True, "first_index": 2},
        collect_unique_evidence_summaries(linked),
    )
    packet_text = str(packet)
    for forbidden in FORBIDDEN_COLUMNS:
        assert forbidden not in packet_text


def test_percentage_formatting() -> None:
    assert format_metric(0.25, "Percentage") == "25.00%"
    assert format_metric(0.25, "Decimal") == "0.2500"


def test_app_navigation_imports_source_localization_renderer() -> None:
    app = importlib.import_module("dashboard.app")
    assert app.render_source_localization.__module__ == "dashboard.views.source_localization"

