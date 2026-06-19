"""Tests for the GenAI Reports dashboard view."""

from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd
import pytest

from dashboard.views.genai_reports import (
    FORBIDDEN_FIELDS,
    build_expected_actual_matrix,
    build_report_packet,
    calculate_claim_kpis,
    calculate_report_kpis,
    extract_evidence_citations,
    extract_report_sections,
    filter_claims,
    filter_manifest,
    find_unknown_citations,
    get_file_status,
    index_evidence_items,
    navigate_report,
    normalize_bool,
    safe_export_claims,
    safe_export_controlled_audit,
    safe_export_evidence,
    safe_export_report_scores,
    safe_report_relative_path,
    sanitize_report_filename,
    select_default_report,
    strip_forbidden_recursive,
    summarize_controlled_audit,
    token_difference,
    validate_claim_table,
    validate_evaluation_json,
    validate_evidence_pack,
    validate_manifest,
    validate_report_scores,
)


def _manifest() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "batch_id": "B002",
                "gnn_risk_score": 0.8,
                "requested_mode": "template",
                "used_mode": "template",
                "llm_fallback_used": "False",
                "structural_fallback_used": False,
                "evidence_item_count": 10,
                "citation_count": 12,
                "report_path": "results/reports/B002_investigation.md",
                "evidence_path": "results/reports/B002_evidence.json",
                "consumer_summary_path": "results/reports/B002_consumer.txt",
            },
            {
                "batch_id": "B001",
                "gnn_risk_score": 0.95,
                "requested_mode": "template",
                "used_mode": "template",
                "llm_fallback_used": False,
                "structural_fallback_used": False,
                "evidence_item_count": 12,
                "citation_count": 16,
                "report_path": "results/reports/B001_investigation.md",
                "evidence_path": "results/reports/B001_evidence.json",
                "consumer_summary_path": "results/reports/B001_consumer.txt",
            },
        ]
    )


def _scores() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "batch_id": "B001",
                "requested_mode": "template",
                "used_mode": "template",
                "llm_fallback_used": False,
                "structural_fallback_used": False,
                "total_claim_count": 5,
                "factual_claim_count": 4,
                "non_factual_claim_count": 1,
                "verified_claim_count": 4,
                "contradicted_claim_count": 0,
                "unsupported_claim_count": 0,
                "uncited_factual_claim_count": 0,
                "unknown_citation_count": 0,
                "citation_coverage_rate": 1.0,
                "factual_consistency_rate": 1.0,
                "hallucination_rate": 0.0,
                "evidence_item_count": 3,
            },
            {
                "batch_id": "B002",
                "requested_mode": "template",
                "used_mode": "template",
                "llm_fallback_used": False,
                "structural_fallback_used": False,
                "total_claim_count": 4,
                "factual_claim_count": 3,
                "non_factual_claim_count": 1,
                "verified_claim_count": 2,
                "contradicted_claim_count": 1,
                "unsupported_claim_count": 0,
                "uncited_factual_claim_count": 0,
                "unknown_citation_count": 0,
                "citation_coverage_rate": 0.75,
                "factual_consistency_rate": 2 / 3,
                "hallucination_rate": 1 / 3,
                "evidence_item_count": 2,
            },
        ]
    )


def _claims() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "batch_id": "B001",
                "claim_id": "C1",
                "section": "Summary",
                "claim_text": "Batch B001 risk score is 1.0000.",
                "evidence_ids": "E1",
                "cited_evidence_types": "risk_assessment",
                "claim_type": "risk_assessment",
                "factual": "True",
                "status": "verified",
                "failure_reasons": "",
            },
            {
                "batch_id": "B001",
                "claim_id": "C2",
                "section": "Recommended Action",
                "claim_text": "Recommended action: inspect.",
                "evidence_ids": "",
                "cited_evidence_types": "",
                "claim_type": "recommendation",
                "factual": False,
                "status": "non_factual",
                "failure_reasons": "",
            },
            {
                "batch_id": "B002",
                "claim_id": "C1",
                "section": "Timeline",
                "claim_text": "Event EV1 occurred at node M001.",
                "evidence_ids": "E2",
                "cited_evidence_types": "timeline_event",
                "claim_type": "timeline_event",
                "factual": True,
                "status": "contradicted",
                "failure_reasons": "Wrong node",
            },
            {
                "batch_id": "B002",
                "claim_id": "C2",
                "section": "Findings",
                "claim_text": "Unsupported factual sentence.",
                "evidence_ids": "",
                "cited_evidence_types": "",
                "claim_type": "generic_factual",
                "factual": True,
                "status": "unsupported",
                "failure_reasons": "No citation",
            },
        ]
    )


def _evidence_pack() -> dict:
    return {
        "batch_id": "B001",
        "evidence_items": [
            {
                "evidence_id": "E1",
                "evidence_type": "risk_assessment",
                "facts": {"batch_id": "B001", "gnn_risk_score": 0.99, "true_source_node_id": "secret"},
                "source": "data/batch_risk_scores.csv",
            },
            {
                "evidence_id": "E2",
                "evidence_type": "timeline_event",
                "facts": {"event_id": "EV1", "node_id": "M001"},
                "source": "data/events.csv",
            },
        ],
    }


def _eval_json() -> dict:
    return {
        "aggregate_metrics": {"report_count": 2, "micro_factual_consistency_rate": 1.0},
        "controlled_corruption_audit": {
            "total_corruptions": 2,
            "detected_corruptions": 2,
            "detection_rate": 1.0,
            "excluded_from_primary_metrics": True,
            "examples": [
                {
                    "corruption_type": "risk_score_corruption",
                    "original_claim": "risk score 1.0000",
                    "corrupted_claim": "risk score 0.1234",
                    "expected_detection": "contradicted",
                    "actual_status": "contradicted",
                    "detected": True,
                    "failure_reason": "Wrong score",
                },
                {
                    "corruption_type": "unknown_citation_corruption",
                    "original_claim": "Batch B001. [E1]",
                    "corrupted_claim": "Batch B001. [E999]",
                    "expected_detection": "unsupported",
                    "actual_status": "unsupported",
                    "detected": True,
                    "failure_reason": "Unknown citation",
                },
            ],
        },
    }


def test_manifest_required_columns() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_manifest(_manifest().drop(columns=["report_path"]))


def test_empty_batch_id_rejection() -> None:
    df = _manifest()
    df.loc[0, "batch_id"] = ""
    with pytest.raises(ValueError, match="non-empty"):
        validate_manifest(df)


def test_duplicate_manifest_handling() -> None:
    df = pd.concat([_manifest(), _manifest().head(1)], ignore_index=True)
    prepared = validate_manifest(df)
    assert prepared["batch_id"].is_unique


def test_negative_count_rejection() -> None:
    df = _manifest()
    df.loc[0, "citation_count"] = -1
    with pytest.raises(ValueError, match="non-negative"):
        validate_manifest(df)


def test_invalid_risk_score_rejection() -> None:
    df = _manifest()
    df.loc[0, "gnn_risk_score"] = 2
    with pytest.raises(ValueError, match="between 0 and 1"):
        validate_manifest(df)


def test_boolean_normalization() -> None:
    assert normalize_bool("yes") is True
    assert normalize_bool("0") is False


def test_forbidden_manifest_column_rejection() -> None:
    df = _manifest()
    df["y_true"] = 1
    with pytest.raises(ValueError, match="forbidden"):
        validate_manifest(df)


def test_allowed_report_path_resolution(tmp_path: Path) -> None:
    path = safe_report_relative_path("results/reports/B001_evidence.json")
    assert path == "results/reports/B001_evidence.json"


def test_path_traversal_rejection() -> None:
    with pytest.raises(ValueError, match="traversal"):
        safe_report_relative_path("results/reports/../secret.json")


def test_absolute_external_path_rejection() -> None:
    with pytest.raises(ValueError, match="project-relative"):
        safe_report_relative_path("C:/tmp/secret.json")


def test_report_section_extraction() -> None:
    sections = extract_report_sections("# Title\n\n## Summary\nText\n\n## Findings\nMore")
    assert sections["Summary"] == "Text"
    assert sections["Findings"] == "More"


def test_citation_extraction() -> None:
    citations = extract_evidence_citations("A [E1] B [E2][E1]")
    assert citations == ["E1", "E2"]


def test_duplicate_citation_handling() -> None:
    assert extract_evidence_citations("[E1] [E1] [E1]") == ["E1"]


def test_unknown_citation_detection() -> None:
    index = {"E1": {"evidence_id": "E1"}}
    assert find_unknown_citations(["E1", "E999"], index) == ["E999"]


def test_valid_evidence_pack() -> None:
    items = validate_evidence_pack(_evidence_pack())
    assert len(items) == 2
    assert items[0]["facts"]["batch_id"] == "B001"


def test_malformed_evidence_pack() -> None:
    with pytest.raises(ValueError, match="object or list"):
        validate_evidence_pack("not-json-object")


def test_duplicate_evidence_id_rejection() -> None:
    pack = _evidence_pack()
    pack["evidence_items"].append(pack["evidence_items"][0].copy())
    with pytest.raises(ValueError, match="Duplicate evidence ID"):
        validate_evidence_pack(pack)


def test_recursive_forbidden_key_removal() -> None:
    sanitized = strip_forbidden_recursive({"a": {"true_source_node_id": "secret", "ok": 1}})
    assert sanitized == {"a": {"ok": 1}}


def test_score_table_required_columns() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_report_scores(_scores().drop(columns=["hallucination_rate"]))


def test_invalid_metric_rate_rejection() -> None:
    df = _scores()
    df.loc[0, "citation_coverage_rate"] = 1.5
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_report_scores(df)


def test_invalid_claim_count_relationship_rejection() -> None:
    df = _scores()
    df.loc[0, "verified_claim_count"] = 99
    with pytest.raises(ValueError, match="cannot exceed factual"):
        validate_report_scores(df)


def test_claim_table_required_columns() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_claim_table(_claims().drop(columns=["claim_text"]))


def test_invalid_claim_status_rejection() -> None:
    df = _claims()
    df.loc[0, "status"] = "invented"
    with pytest.raises(ValueError, match="Invalid claim status"):
        validate_claim_table(df)


def test_factual_flag_normalization() -> None:
    claims = validate_claim_table(_claims())
    assert claims.loc[0, "factual"] is True or bool(claims.loc[0, "factual"]) is True


def test_duplicate_claim_handling() -> None:
    claims = validate_claim_table(pd.concat([_claims(), _claims().head(1)], ignore_index=True))
    assert not claims.duplicated(["batch_id", "claim_id"]).any()


def test_claim_search() -> None:
    claims = validate_claim_table(_claims())
    filtered = filter_claims(claims, search_text="EV1")
    assert filtered["claim_id"].tolist() == ["C1"]
    assert filtered["batch_id"].tolist() == ["B002"]


def test_claim_status_filtering() -> None:
    claims = validate_claim_table(_claims())
    filtered = filter_claims(claims, statuses=["contradicted"])
    assert set(filtered["status"]) == {"contradicted"}


def test_factual_non_factual_filtering() -> None:
    claims = validate_claim_table(_claims())
    filtered = filter_claims(claims, factual_filter="Non-factual")
    assert filtered["status"].tolist() == ["non_factual"]


def test_failed_only_filtering() -> None:
    claims = validate_claim_table(_claims())
    filtered = filter_claims(claims, failed_only=True)
    assert set(filtered["status"]) == {"contradicted", "unsupported"}


def test_evidence_type_filtering() -> None:
    claims = validate_claim_table(_claims())
    filtered = filter_claims(claims, evidence_type="timeline_event")
    assert filtered["claim_text"].iloc[0].startswith("Event")


def test_empty_claim_result() -> None:
    claims = validate_claim_table(_claims())
    assert filter_claims(claims, search_text="missing").empty


def test_claim_kpi_calculation() -> None:
    claims = validate_claim_table(_claims())
    kpis = calculate_claim_kpis(claims)
    assert kpis["claims_shown"] == 4
    assert kpis["verified_claims"] == 1
    assert kpis["citation_coverage"] == 0.5


def test_report_kpi_calculation() -> None:
    scores = validate_report_scores(_scores())
    kpis = calculate_report_kpis(scores)
    assert kpis["report_count"] == 2
    assert kpis["total_factual_claims"] == 7


def test_controlled_audit_summary() -> None:
    summary = summarize_controlled_audit(_eval_json()["controlled_corruption_audit"])
    assert summary["total_corruptions"] == 2
    assert summary["detected_corruptions"] == 2


def test_controlled_audit_excluded_from_primary_flag() -> None:
    summary = summarize_controlled_audit(_eval_json()["controlled_corruption_audit"])
    assert summary["excluded_from_primary_metrics"] is True


def test_expected_versus_actual_matrix() -> None:
    matrix = build_expected_actual_matrix(_eval_json()["controlled_corruption_audit"]["examples"])
    assert set(matrix["actual_status"]) == {"contradicted", "unsupported"}


def test_original_and_corrupted_claims_remain_separate() -> None:
    example = _eval_json()["controlled_corruption_audit"]["examples"][0]
    diff = token_difference(example["original_claim"], example["corrupted_claim"])
    assert not diff.empty
    assert example["original_claim"] != example["corrupted_claim"]


def test_controlled_examples_are_not_inserted_into_real_claim_table() -> None:
    claims = validate_claim_table(_claims())
    examples = _eval_json()["controlled_corruption_audit"]["examples"]
    assert not any(example["corrupted_claim"] in set(claims["claim_text"]) for example in examples)


def test_safe_report_packet() -> None:
    items = validate_evidence_pack(_evidence_pack())
    packet = build_report_packet(
        validate_manifest(_manifest()).iloc[0].to_dict(),
        "Report [E1]",
        "Summary",
        items,
        {"factual_consistency_rate": 1.0, "batch_authenticity": "secret"},
    )
    packet_text = str(packet)
    assert "batch_authenticity" not in packet_text
    assert "true_source_node_id" not in packet_text


def test_safe_evidence_export() -> None:
    items = validate_evidence_pack(_evidence_pack())
    export = safe_export_evidence(items)
    assert "true_source_node_id" not in str(export)


def test_safe_report_score_export() -> None:
    scores = validate_report_scores(_scores())
    export = safe_export_report_scores(scores)
    assert not FORBIDDEN_FIELDS.intersection(export.columns)


def test_safe_claim_export() -> None:
    claims = validate_claim_table(_claims())
    export = safe_export_claims(claims)
    assert not FORBIDDEN_FIELDS.intersection(export.columns)


def test_safe_controlled_audit_export() -> None:
    audit = safe_export_controlled_audit({"examples": [{"claim": "x", "y_true": 1}]})
    assert "y_true" not in str(audit)


def test_forbidden_fields_absent_from_every_export() -> None:
    items = validate_evidence_pack(_evidence_pack())
    exports = [
        safe_export_evidence(items),
        safe_export_report_scores(validate_report_scores(_scores())).to_dict("records"),
        safe_export_claims(validate_claim_table(_claims())).to_dict("records"),
        safe_export_controlled_audit({"true_source_node_id": "secret", "examples": []}),
    ]
    for exported in exports:
        assert not any(field in str(exported) for field in FORBIDDEN_FIELDS)


def test_missing_report_file_state(tmp_path: Path) -> None:
    status = get_file_status("results/reports/missing.md", tmp_path)
    assert status["status"] == "Missing"


def test_malformed_evidence_state() -> None:
    with pytest.raises(ValueError):
        validate_evidence_pack({"evidence_items": "bad"})


def test_validation_json_missing_sections() -> None:
    assert validate_evaluation_json({}) == ["aggregate_metrics", "controlled_corruption_audit"]


def test_default_report_selection_and_navigation() -> None:
    manifest = validate_manifest(_manifest())
    assert select_default_report(manifest) == "B001"
    assert navigate_report(["B001", "B002"], "B001", 1) == "B002"
    assert navigate_report(["B001", "B002"], "B001", -1) == "B002"


def test_report_filtering() -> None:
    manifest = validate_manifest(_manifest())
    filtered = filter_manifest(manifest, batch_search="B001", min_evidence_count=10, min_citation_count=10)
    assert filtered["batch_id"].tolist() == ["B001"]


def test_report_filename_sanitization() -> None:
    assert sanitize_report_filename("B001/../x") == "B001_.._x"


def test_index_evidence_items() -> None:
    items = validate_evidence_pack(_evidence_pack())
    assert set(index_evidence_items(items)) == {"E1", "E2"}


def test_app_navigation_imports_genai_reports_renderer() -> None:
    app = importlib.import_module("dashboard.app")
    assert app.render_genai_reports.__module__ == "dashboard.views.genai_reports"
