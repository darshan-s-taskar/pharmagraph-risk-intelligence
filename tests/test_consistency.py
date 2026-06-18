"""Tests for deterministic GenAI factual-consistency checking."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.genai.consistency import (
    ClaimResult,
    ExtractedClaim,
    ReportEvaluation,
    approximately_equal,
    calculate_aggregate_metrics,
    evaluate_report,
    extract_claims,
    extract_uncited_factual_candidates,
    index_evidence_pack,
    parse_numeric_values,
    run_consistency_evaluation,
    select_consistency_batches,
    verify_claim,
)


def _config(tolerance: float = 0.0001) -> dict:
    return {
        "genai": {
            "consistency": {
                "report_count": 30,
                "numeric_tolerance": tolerance,
                "require_factual_citations": True,
                "fail_unknown_evidence_ids": True,
                "failed_example_limit": 3,
                "outputs": {
                    "json": "results/genai_eval.json",
                    "markdown": "results/genai_eval.md",
                    "report_scores_csv": "results/genai_report_scores.csv",
                    "claims_csv": "results/genai_claims.csv",
                    "figure": "results/figures/genai_consistency.png",
                },
                "corruption_audit": {"enabled": True, "examples_per_type": 1},
            }
        }
    }


def _pipeline_config(tmp_path: Path, report_count: int = 30) -> dict:
    return {
        "project": {"name": "PharmaGraph-Integrity", "seed": 42},
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "results_dir": str(tmp_path / "results"),
        },
        "genai": {
            "mode": "template",
            "timeout_seconds": 1,
            "max_retries": 0,
            "temperature": 0.0,
            "max_tokens": 500,
            "openai_compatible": {
                "endpoint": "",
                "model": "",
                "api_key_env": "TEST_PHARMAGRAPH_LLM_KEY",
            },
            "ollama": {"endpoint": "http://localhost:11434/api/chat", "model": ""},
            "reports": {
                "report_count": 5,
                "max_suspects": 1,
                "max_timeline_events": 2,
                "output_dir": str(tmp_path / "results" / "reports"),
                "manifest_csv": str(tmp_path / "results" / "reports" / "report_manifest.csv"),
                "summary_json": str(tmp_path / "results" / "genai_generation.json"),
            },
            "consistency": {
                "report_count": report_count,
                "numeric_tolerance": 0.0001,
                "require_factual_citations": True,
                "fail_unknown_evidence_ids": True,
                "failed_example_limit": 3,
                "outputs": {
                    "json": str(tmp_path / "results" / "genai_eval.json"),
                    "markdown": str(tmp_path / "results" / "genai_eval.md"),
                    "report_scores_csv": str(tmp_path / "results" / "genai_report_scores.csv"),
                    "claims_csv": str(tmp_path / "results" / "genai_claims.csv"),
                    "figure": str(tmp_path / "results" / "figures" / "genai_consistency.png"),
                },
                "corruption_audit": {"enabled": True, "examples_per_type": 1},
            },
        },
    }


def _write_pipeline_inputs(tmp_path: Path, flagged_count: int = 30, total_count: int = 32) -> dict[str, pd.DataFrame]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    batch_ids = [f"B{i:03d}" for i in range(1, total_count + 1)]
    flagged_ids = set(batch_ids[:flagged_count])
    batches = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "drug_id": [f"DRUG{i:03d}" for i in range(1, total_count + 1)],
            "drug_name": ["Drug"] * total_count,
            "quantity": [100 + i for i in range(total_count)],
            "manufacturing_date": ["2025-01-01"] * total_count,
            "expiry_date": ["2026-01-01"] * total_count,
            "serialization_id": [f"SER{i:04d}" for i in range(1, total_count + 1)],
            "declared_manufacturer": ["M001"] * total_count,
        }
    )
    risk_scores = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "graph_index": list(range(total_count)),
            "split": ["test"] * total_count,
            "gnn_risk_score": [1.0 - (i * 0.001) for i in range(total_count)],
            "gnn_prediction": [1 if batch_id in flagged_ids else 0 for batch_id in batch_ids],
        }
    )
    inspection_plan = pd.DataFrame(
        {
            "inspection_rank": list(range(1, total_count + 1)),
            "batch_id": batch_ids,
            "split": ["test"] * total_count,
            "gnn_risk_score": risk_scores["gnn_risk_score"],
            "gnn_prediction": risk_scores["gnn_prediction"],
            "selected_under_default_budget": [i <= flagged_count for i in range(1, total_count + 1)],
        }
    )
    events = pd.DataFrame(
        {
            "event_id": [f"EV{i:06d}" for i in range(1, total_count + 1)],
            "batch_id": batch_ids,
            "event_type": ["manufactured"] * total_count,
            "timestamp": ["2025-01-01 00:00:00"] * total_count,
            "node_id": ["M001"] * total_count,
            "related_node_id": [""] * total_count,
            "shipment_id": [f"SHP{i:04d}" for i in range(1, total_count + 1)],
            "scan_count": [1] * total_count,
            "temperature_c": [21.0] * total_count,
        }
    )
    violations = pd.DataFrame(
        {
            "violation_id": [f"V{i:04d}" for i in range(1, total_count + 1)],
            "batch_id": batch_ids,
            "node_id": ["M001"] * total_count,
            "rule_name": ["missing_handover"] * total_count,
            "severity": ["medium"] * total_count,
            "event_id": events["event_id"],
            "related_event_id": events["event_id"],
        }
    )
    suspects = pd.DataFrame(
        {
            "batch_id": batch_ids,
            "batch_risk_score": risk_scores["gnn_risk_score"],
            "rank": [1] * total_count,
            "suspect_node_id": ["D001"] * total_count,
            "suspect_role": ["distributor"] * total_count,
            "suspect_score": [0.5] * total_count,
            "on_path": [True] * total_count,
            "embedding_similarity": [0.8] * total_count,
            "actor_risk": [0.4] * total_count,
            "violation_signal": [1.0] * total_count,
            "path_proximity": [0.5] * total_count,
            "evidence_summary": ["On batch path; high embedding similarity."] * total_count,
        }
    )
    nodes = pd.DataFrame({"node_id": ["M001", "D001"], "role": ["manufacturer", "distributor"]})
    frames = {
        "batches": batches,
        "batch_risk_scores": risk_scores,
        "inspection_plan": inspection_plan,
        "events": events,
        "violations": violations,
        "source_suspects": suspects,
        "nodes": nodes,
    }
    for name, dataframe in frames.items():
        dataframe.to_csv(data_dir / f"{name}.csv", index=False)
    return frames


def _evidence_pack() -> dict:
    return {
        "project": "PharmaGraph-Integrity",
        "batch_id": "B001",
        "purpose": "operational_integrity_investigation",
        "evidence_items": [
            {
                "evidence_id": "E1",
                "evidence_type": "batch_metadata",
                "facts": {
                    "batch_id": "B001",
                    "drug_id": "DRUG001",
                    "quantity": 100,
                    "manufacturing_date": "2025-01-01",
                    "expiry_date": "2026-01-01",
                    "serialization_id": "SER0001",
                    "declared_manufacturer": "M001",
                },
                "source": "data/batches.csv",
            },
            {
                "evidence_id": "E2",
                "evidence_type": "risk_assessment",
                "facts": {
                    "batch_id": "B001",
                    "gnn_risk_score": 0.999977,
                    "gnn_prediction": 1,
                    "split": "test",
                    "interpretation": "flagged for investigation",
                },
                "source": "data/batch_risk_scores.csv",
            },
            {
                "evidence_id": "E3",
                "evidence_type": "inspection_plan",
                "facts": {
                    "batch_id": "B001",
                    "inspection_rank": 7,
                    "selected_under_default_budget": True,
                },
                "source": "data/inspection_plan.csv",
            },
            {
                "evidence_id": "E4",
                "evidence_type": "timeline_summary",
                "facts": {
                    "event_count": 2,
                    "first_event_timestamp": "2025-01-01 00:00:00",
                    "last_event_timestamp": "2025-01-02 00:00:00",
                },
                "source": "data/events.csv",
            },
            {
                "evidence_id": "E5",
                "evidence_type": "timeline_event",
                "facts": {
                    "event_id": "EV001",
                    "event_type": "manufactured",
                    "timestamp": "2025-01-01 00:00:00",
                    "node_id": "M001",
                    "shipment_id": "SHP001",
                    "scan_count": 1,
                    "temperature_c": 21.5,
                },
                "source": "data/events.csv",
            },
            {
                "evidence_id": "E6",
                "evidence_type": "timeline_event",
                "facts": {
                    "event_id": "EV002",
                    "event_type": "received",
                    "timestamp": "2025-01-02 00:00:00",
                    "node_id": "D001",
                    "related_node_id": "M001",
                    "shipment_id": "SHP002",
                    "scan_count": 1,
                    "temperature_c": 22.0,
                },
                "source": "data/events.csv",
            },
            {
                "evidence_id": "E7",
                "evidence_type": "violation_summary",
                "facts": {
                    "violation_count": 1,
                    "counts_by_rule": {"missing_handover": 1},
                    "counts_by_severity": {"medium": 1},
                },
                "source": "data/violations.csv",
            },
            {
                "evidence_id": "E8",
                "evidence_type": "custody_violation",
                "facts": {
                    "rule_name": "missing_handover",
                    "severity": "medium",
                    "node_id": "D001",
                    "event_id": "EV002",
                    "related_event_id": "EV001",
                },
                "source": "data/violations.csv",
            },
            {
                "evidence_id": "E9",
                "evidence_type": "ranked_suspect",
                "facts": {
                    "rank": 1,
                    "suspect_node_id": "D001",
                    "suspect_role": "distributor",
                    "suspect_score": 0.7021,
                    "on_path": True,
                    "embedding_similarity": 0.8,
                    "actor_risk": 0.4,
                    "violation_signal": 1.0,
                    "path_proximity": 0.5,
                },
                "source": "data/source_suspects.csv",
            },
        ],
    }


def _verify(text: str, tolerance: float = 0.0001) -> ClaimResult:
    evidence_index = index_evidence_pack(_evidence_pack())
    claim = extract_claims(text)[0]
    return verify_claim(claim, evidence_index, tolerance)


def _evaluate(report: str, tolerance: float = 0.0001) -> ReportEvaluation:
    return evaluate_report(report, _evidence_pack(), _config(tolerance))


def test_correct_batch_metadata_claim_is_verified() -> None:
    result = _verify("Batch B001 is recorded as drug DRUG001 with quantity 100. [E1]")
    assert result.status == "verified"
    assert result.claim_type == "batch_metadata"


def test_wrong_batch_id_is_contradicted() -> None:
    result = _verify("Batch B999 is recorded as drug DRUG001. [E1]")
    assert result.status == "contradicted"


def test_wrong_drug_id_is_contradicted() -> None:
    result = _verify("Batch B001 is recorded as drug DRUG999. [E1]")
    assert result.status == "contradicted"


def test_correct_risk_score_is_verified() -> None:
    result = _verify("The batch received an integrity-risk score of 0.999977. [E2]")
    assert result.status == "verified"
    assert result.claim_type == "risk_assessment"


def test_rounded_risk_score_within_tolerance_is_verified() -> None:
    result = _verify("The batch received an integrity-risk score of 1.0000. [E2]")
    assert result.status == "verified"


def test_wrong_risk_score_is_contradicted() -> None:
    result = _verify("The batch received an integrity-risk score of 0.8123. [E2]")
    assert result.status == "contradicted"


def test_flagged_for_investigation_matches_prediction_one() -> None:
    result = _verify("The batch was flagged for investigation. [E2]")
    assert result.status == "verified"


def test_confirmed_counterfeit_is_rejected() -> None:
    result = _verify("The batch is confirmed counterfeit. [E2]")
    assert result.status == "contradicted"


def test_correct_inspection_rank_is_verified() -> None:
    result = _verify("The inspection plan rank is 7. [E3]")
    assert result.status == "verified"
    assert result.claim_type == "inspection_plan"


def test_wrong_inspection_rank_is_contradicted() -> None:
    result = _verify("The inspection plan rank is 8. [E3]")
    assert result.status == "contradicted"


def test_selected_budget_boolean_is_verified() -> None:
    result = _verify("The batch is selected under the default inspection budget. [E3]")
    assert result.status == "verified"


def test_correct_timeline_count_is_verified() -> None:
    result = _verify("The evidence pack records 2 timeline events for this batch. [E4]")
    assert result.status == "verified"
    assert result.claim_type == "timeline_summary"


def test_wrong_timeline_count_is_contradicted() -> None:
    result = _verify("The evidence pack records 3 timeline events for this batch. [E4]")
    assert result.status == "contradicted"


def test_correct_event_id_type_time_node_claim_is_verified() -> None:
    result = _verify("Event EV001 recorded manufactured at 2025-01-01 00:00:00 at node M001. [E5]")
    assert result.status == "verified"
    assert result.claim_type == "timeline_event"


def test_fabricated_event_id_is_contradicted() -> None:
    result = _verify("Event EV999 recorded manufactured at 2025-01-01 00:00:00 at node M001. [E5]")
    assert result.status == "contradicted"


def test_fabricated_timestamp_is_contradicted() -> None:
    result = _verify("Event EV001 recorded manufactured at 2025-02-01 00:00:00 at node M001. [E5]")
    assert result.status == "contradicted"


def test_correct_violation_count_is_verified() -> None:
    result = _verify("The evidence pack records 1 custody-rule violations for this batch. [E7]")
    assert result.status == "verified"
    assert result.claim_type == "violation_summary"


def test_wrong_violation_count_is_contradicted() -> None:
    result = _verify("The evidence pack records 2 custody-rule violations for this batch. [E7]")
    assert result.status == "contradicted"


def test_correct_rule_severity_node_claim_is_verified() -> None:
    result = _verify("Custody rule missing_handover recorded severity medium at node D001. [E8]")
    assert result.status == "verified"
    assert result.claim_type == "custody_violation"


def test_wrong_violation_node_is_contradicted() -> None:
    result = _verify("Custody rule missing_handover recorded severity medium at node D999. [E8]")
    assert result.status == "contradicted"


def test_correct_suspect_rank_node_role_score_is_verified() -> None:
    result = _verify("Ranked source candidate 1 is distributor D001 with suspect score 0.7021. [E9]")
    assert result.status == "verified"
    assert result.claim_type == "source_candidate"


def test_wrong_suspect_score_is_contradicted() -> None:
    result = _verify("Ranked source candidate 1 is distributor D001 with suspect score 0.8123. [E9]")
    assert result.status == "contradicted"


def test_recommendation_is_non_factual() -> None:
    result = _verify("Recommended action: inspect the physical batch. [E2]")
    assert result.status == "non_factual"
    assert result.factual is False


def test_mixed_suspect_plus_caution_verifies_factual_part() -> None:
    result = _verify(
        "Ranked source candidate 1 is distributor D001 with suspect score 0.7021; "
        "this ranking is an investigative lead rather than proof of misconduct. [E9]"
    )
    assert result.status == "verified"


def test_multiple_valid_citations_are_supported() -> None:
    result = _verify("Batch B001 received an integrity-risk score of 1.0000. [E1][E2]")
    assert result.status == "verified"
    assert result.claim_type == "mixed_evidence"


def test_unknown_evidence_id_is_unsupported() -> None:
    result = _verify("Batch B001 is recorded as drug DRUG001. [E999]")
    assert result.status == "unsupported"
    assert "Unknown evidence ID: E999" in result.failure_reasons


def test_missing_citation_on_factual_sentence_is_unsupported() -> None:
    evaluation = _evaluate("Batch B001 is recorded as drug DRUG001.")
    assert evaluation.unsupported_claim_count == 1
    assert evaluation.citation_coverage_rate == 0.0


def test_markdown_headings_are_ignored() -> None:
    claims = extract_claims("# Report [E1]\n\n## Summary\nBatch B001 is recorded as drug DRUG001. [E1]")
    assert len(claims) == 1
    assert claims[0].section == "Summary"


def test_bullet_prefixes_are_handled() -> None:
    claims = extract_claims("- Event EV001 recorded manufactured at 2025-01-01 00:00:00 at node M001. [E5]")
    assert claims[0].text.startswith("Event EV001")


def test_claim_ids_are_deterministic() -> None:
    report = "Batch B001 is recorded as drug DRUG001. [E1]\nThe inspection plan rank is 7. [E3]"
    assert [claim.claim_id for claim in extract_claims(report)] == ["C1", "C2"]
    assert [claim.claim_id for claim in extract_claims(report)] == ["C1", "C2"]


def test_evidence_ids_must_be_sequential() -> None:
    pack = _evidence_pack()
    pack["evidence_items"][1]["evidence_id"] = "E99"
    with pytest.raises(ValueError, match="sequential"):
        index_evidence_pack(pack)


def test_duplicate_evidence_ids_are_rejected() -> None:
    pack = _evidence_pack()
    pack["evidence_items"][1]["evidence_id"] = "E1"
    with pytest.raises(ValueError, match="duplicate|unique"):
        index_evidence_pack(pack)


def test_nan_in_evidence_is_rejected() -> None:
    pack = _evidence_pack()
    pack["evidence_items"][1]["facts"]["gnn_risk_score"] = np.nan
    with pytest.raises(ValueError, match="NaN|Infinity"):
        index_evidence_pack(pack)


def test_infinity_in_evidence_is_rejected() -> None:
    pack = _evidence_pack()
    pack["evidence_items"][1]["facts"]["gnn_risk_score"] = np.inf
    with pytest.raises(ValueError, match="NaN|Infinity"):
        index_evidence_pack(pack)


def test_banned_ground_truth_field_is_rejected_recursively() -> None:
    pack = _evidence_pack()
    pack["evidence_items"][0]["facts"]["nested"] = {"batch_authenticity": "counterfeit"}
    with pytest.raises(ValueError, match="batch_authenticity"):
        index_evidence_pack(pack)


def test_report_with_no_factual_claims_raises_value_error() -> None:
    report = "Recommended action: inspect the physical batch. [E2]"
    with pytest.raises(ValueError, match="no factual claims"):
        _evaluate(report)


def test_consistency_and_hallucination_rates_sum_to_one() -> None:
    evaluation = _evaluate("Batch B001 is recorded as drug DRUG001. [E1]\nThe inspection plan rank is 8. [E3]")
    assert approximately_equal(evaluation.factual_consistency_rate + evaluation.hallucination_rate, 1.0, 1e-9)


def test_fully_correct_report_scores_one_consistency() -> None:
    report = (
        "Batch B001 is recorded as drug DRUG001. [E1]\n"
        "The inspection plan rank is 7. [E3]\n"
        "Event EV001 recorded manufactured at 2025-01-01 00:00:00 at node M001. [E5]"
    )
    evaluation = _evaluate(report)
    assert evaluation.factual_consistency_rate == pytest.approx(1.0)
    assert evaluation.hallucination_rate == pytest.approx(0.0)


def test_one_correct_and_one_false_claim_scores_half() -> None:
    report = "Batch B001 is recorded as drug DRUG001. [E1]\nThe inspection plan rank is 8. [E3]"
    evaluation = _evaluate(report)
    assert evaluation.factual_consistency_rate == pytest.approx(0.5)
    assert evaluation.hallucination_rate == pytest.approx(0.5)


def test_paragraph_with_multiple_cited_sentences_is_split() -> None:
    claims = extract_claims(
        "Batch B001 is recorded as drug DRUG001. [E1] The inspection plan rank is 7. [E3]"
    )
    assert [claim.claim_id for claim in claims] == ["C1", "C2"]
    assert claims[1].evidence_ids == ["E3"]


def test_uncited_factual_candidates_detect_numeric_and_identifier_lines() -> None:
    candidates = extract_uncited_factual_candidates(
        "Recommended action: inspect.\nBatch B001 has score 0.5.\nPlain caution text."
    )
    assert candidates == ["Batch B001 has score 0.5."]


def test_parse_numeric_values_ignores_evidence_and_batch_ids() -> None:
    assert parse_numeric_values("Batch B001 scored 0.5. [E9]") == [0.5]


def test_dataclasses_are_returned_from_evaluation() -> None:
    evaluation = _evaluate("Batch B001 is recorded as drug DRUG001. [E1]")
    assert isinstance(evaluation, ReportEvaluation)
    assert isinstance(evaluation.claim_results[0], ClaimResult)
    assert isinstance(extract_claims("Batch B001 is recorded. [E1]")[0], ExtractedClaim)


def test_top_risk_flagged_batches_are_selected_deterministically(tmp_path: Path) -> None:
    inputs = _write_pipeline_inputs(tmp_path, flagged_count=2, total_count=3)
    selected = select_consistency_batches(inputs, _pipeline_config(tmp_path, report_count=2))
    assert selected == ["B001", "B002"]
    assert "B003" not in selected


def test_exact_configured_count_is_selected(tmp_path: Path) -> None:
    inputs = _write_pipeline_inputs(tmp_path, flagged_count=5, total_count=7)
    selected = select_consistency_batches(inputs, _pipeline_config(tmp_path, report_count=3))
    assert len(selected) == 3


def test_insufficient_flagged_batches_raises_value_error(tmp_path: Path) -> None:
    inputs = _write_pipeline_inputs(tmp_path, flagged_count=2, total_count=5)
    with pytest.raises(ValueError, match="Requested 3 flagged reports but only 2 are available"):
        select_consistency_batches(inputs, _pipeline_config(tmp_path, report_count=3))


def test_thirty_report_evaluations_are_produced(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=30, total_count=32)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=30))
    assert len(result["evaluations"]) == 30
    assert result["payload"]["protocol"]["report_count_evaluated"] == 30


def test_report_score_and_claim_csv_schemas_are_correct(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    assert list(result["report_scores"].columns) == [
        "batch_id",
        "requested_mode",
        "used_mode",
        "llm_fallback_used",
        "structural_fallback_used",
        "total_claim_count",
        "factual_claim_count",
        "non_factual_claim_count",
        "verified_claim_count",
        "contradicted_claim_count",
        "unsupported_claim_count",
        "uncited_factual_claim_count",
        "unknown_citation_count",
        "citation_coverage_rate",
        "factual_consistency_rate",
        "hallucination_rate",
        "evidence_item_count",
    ]
    assert list(result["claims"].columns) == [
        "batch_id",
        "claim_id",
        "section",
        "claim_text",
        "evidence_ids",
        "cited_evidence_types",
        "claim_type",
        "factual",
        "status",
        "failure_reasons",
    ]


def test_json_aggregate_counts_equal_per_report_totals(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    scores = result["report_scores"]
    metrics = result["payload"]["aggregate_metrics"]
    assert metrics["total_claim_count"] == int(scores["total_claim_count"].sum())
    assert metrics["total_factual_claim_count"] == int(scores["factual_claim_count"].sum())
    assert metrics["total_verified_claim_count"] == int(scores["verified_claim_count"].sum())


def test_macro_and_micro_metrics_are_calculated_correctly() -> None:
    scores = pd.DataFrame(
        {
            "factual_claim_count": [2, 2],
            "verified_claim_count": [2, 1],
            "contradicted_claim_count": [0, 1],
            "unsupported_claim_count": [0, 0],
            "total_claim_count": [3, 3],
            "factual_consistency_rate": [1.0, 0.5],
            "hallucination_rate": [0.0, 0.5],
            "citation_coverage_rate": [1.0, 0.5],
            "unknown_citation_count": [0, 0],
            "uncited_factual_claim_count": [0, 1],
            "requested_mode": ["template", "template"],
            "used_mode": ["template", "template"],
            "llm_fallback_used": [False, False],
            "structural_fallback_used": [False, False],
        }
    )
    metrics = calculate_aggregate_metrics(scores)
    assert metrics["macro_factual_consistency_rate"] == pytest.approx(0.75)
    assert metrics["micro_factual_consistency_rate"] == pytest.approx(0.75)
    assert metrics["macro_hallucination_rate"] == pytest.approx(0.25)
    assert metrics["micro_hallucination_rate"] == pytest.approx(0.25)


def test_all_rates_are_finite_and_json_has_no_nan_or_infinity(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    for column in ["citation_coverage_rate", "factual_consistency_rate", "hallucination_rate"]:
        assert np.isfinite(result["report_scores"][column]).all()
        assert result["report_scores"][column].between(0, 1).all()
    json_text = Path(result["outputs"]["json"]).read_text(encoding="utf-8")
    assert "NaN" not in json_text
    assert "Infinity" not in json_text


def test_failed_real_examples_empty_for_correct_template_corpus(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    assert result["failed_claim_examples"] == []


def test_controlled_corruption_audit_detects_all_types(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    audit = result["controlled_corruption_audit"]
    expected_types = {
        "risk_score_corruption",
        "node_id_corruption",
        "timestamp_corruption",
        "count_corruption",
        "unknown_citation_corruption",
        "uncited_claim_corruption",
    }
    assert {example["corruption_type"] for example in audit["examples"]} == expected_types
    assert audit["excluded_from_primary_metrics"] is True
    assert result["payload"]["controlled_corruption_audit"]["excluded_from_primary_metrics"] is True
    assert audit["detection_rate"] == pytest.approx(1.0)
    assert all(example["detected"] for example in audit["examples"])


def test_controlled_audit_is_separate_from_primary_metrics(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    metrics = result["aggregate_metrics"]
    assert metrics["total_contradicted_claim_count"] == 0
    assert metrics["total_unsupported_claim_count"] == 0
    assert result["controlled_corruption_audit"]["detected_corruptions"] == 6
    assert not result["claims"]["claim_text"].str.contains("0.1234", regex=False).any()
    assert not result["claims"]["claim_text"].str.contains("D999999", regex=False).any()
    assert not result["claims"]["claim_text"].str.contains("2099-01-01", regex=False).any()
    claims_csv = pd.read_csv(result["outputs"]["claims_csv"])
    assert not claims_csv["claim_text"].str.contains("0.1234", regex=False).any()
    assert not claims_csv["status"].isin(["contradicted", "unsupported"]).any()


def test_real_factual_totals_are_unchanged_when_corruption_audit_runs(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    with_audit = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    without_audit = run_consistency_evaluation(
        _pipeline_config(tmp_path, report_count=3),
        skip_corruption_audit=True,
    )
    metric_names = [
        "total_claim_count",
        "total_factual_claim_count",
        "total_verified_claim_count",
        "total_contradicted_claim_count",
        "total_unsupported_claim_count",
        "macro_factual_consistency_rate",
        "micro_factual_consistency_rate",
        "macro_hallucination_rate",
        "micro_hallucination_rate",
    ]
    for metric_name in metric_names:
        assert with_audit["aggregate_metrics"][metric_name] == without_audit["aggregate_metrics"][metric_name]
    pd.testing.assert_frame_equal(with_audit["report_scores"], without_audit["report_scores"])


def test_markdown_distinguishes_controlled_corruptions_from_real_failures(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    markdown = Path(result["outputs"]["markdown"]).read_text(encoding="utf-8")
    assert "## Failed Real Claims" in markdown
    assert "No failed factual claims were observed in the evaluated reports." in markdown
    assert "## Controlled Corruption Audit" in markdown
    assert "Controlled corruptions are excluded from all primary real-report metrics." in markdown
    assert "risk_score_corruption" in markdown


def test_figure_is_created(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    assert Path(result["outputs"]["figure"]).exists()


def test_no_label_or_attack_file_is_required(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    data_dir = tmp_path / "data"
    assert not (data_dir / "labels_batches.csv").exists()
    assert not (data_dir / "labels_nodes.csv").exists()
    assert not (data_dir / "labels_edges.csv").exists()
    assert not (data_dir / "attack_manifest.csv").exists()
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    assert result["payload"]["quality_checks"]["ground_truth_files_read"] is False
    assert result["payload"]["quality_checks"]["attack_manifest_read"] is False


def test_no_llm_or_network_call_is_used_by_verifier(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)

    def fail_post(*args, **kwargs):
        raise AssertionError("network should not be used in template-mode evaluation")

    monkeypatch.setattr("src.genai.llm.requests.post", fail_post)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    assert result["payload"]["quality_checks"]["llm_used_as_verifier"] is False


def test_operational_outputs_contain_no_banned_ground_truth_fields(tmp_path: Path) -> None:
    _write_pipeline_inputs(tmp_path, flagged_count=3, total_count=4)
    result = run_consistency_evaluation(_pipeline_config(tmp_path, report_count=3))
    banned = {
        "batch_authenticity",
        "true_source_node_id",
        "attack_types",
        "inspection_priority",
        "is_counterfeit",
        "node_risk_label",
        "edge_risk_label",
    }
    assert banned.isdisjoint(result["report_scores"].columns)
    assert banned.isdisjoint(result["claims"].columns)
