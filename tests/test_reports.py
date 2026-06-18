"""Tests for Day 13 grounded investigation reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.genai.llm import LLMResponse
from src.genai.reports import (
    build_evidence_pack,
    generate_report_for_batch,
    get_evidence_id_by_type,
    render_template_report,
    run_report_generation,
    select_report_batches,
    validate_evidence_pack,
    validate_report_structure,
)


def _config(tmp_path: Path, *, mode: str = "template", report_count: int = 2) -> dict[str, Any]:
    return {
        "project": {"name": "PharmaGraph-Integrity", "seed": 42},
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "results_dir": str(tmp_path / "results"),
        },
        "genai": {
            "mode": mode,
            "timeout_seconds": 1,
            "max_retries": 0,
            "temperature": 0.0,
            "max_tokens": 500,
            "openai_compatible": {
                "endpoint": "",
                "model": "test-model",
                "api_key_env": "TEST_PHARMAGRAPH_LLM_KEY",
            },
            "ollama": {"endpoint": "http://localhost:11434/api/chat", "model": ""},
            "reports": {
                "report_count": report_count,
                "max_suspects": 2,
                "max_timeline_events": 2,
                "output_dir": str(tmp_path / "results" / "reports"),
                "manifest_csv": str(tmp_path / "results" / "reports" / "report_manifest.csv"),
                "summary_json": str(tmp_path / "results" / "genai_generation.json"),
            },
        },
    }


def _inputs() -> dict[str, pd.DataFrame]:
    return {
        "batches": pd.DataFrame(
            {
                "batch_id": ["B001", "B002", "B003"],
                "drug_id": ["DRUG001", "DRUG002", "DRUG003"],
                "drug_name": ["A", "B", "C"],
                "quantity": [100, 200, 300],
                "manufacturing_date": ["2025-01-01", "2025-01-02", "2025-01-03"],
                "expiry_date": ["2026-01-01", "2026-01-02", "2026-01-03"],
                "serialization_id": ["S1", "S2", "S3"],
                "declared_manufacturer": ["M001", "M002", "M003"],
            }
        ),
        "batch_risk_scores": pd.DataFrame(
            {
                "batch_id": ["B001", "B002", "B003"],
                "graph_index": [1, 2, 3],
                "split": ["test", "test", "test"],
                "gnn_risk_score": [0.90, 0.95, 0.99],
                "gnn_prediction": [1, 1, 0],
            }
        ),
        "inspection_plan": pd.DataFrame(
            {
                "inspection_rank": [2, 1, 3],
                "batch_id": ["B001", "B002", "B003"],
                "split": ["test", "test", "test"],
                "gnn_risk_score": [0.90, 0.95, 0.99],
                "gnn_prediction": [1, 1, 0],
                "selected_under_default_budget": [True, True, False],
            }
        ),
        "events": pd.DataFrame(
            {
                "event_id": ["E3", "E1", "E2", "E4"],
                "batch_id": ["B002", "B002", "B002", "B001"],
                "event_type": ["dispensed", "manufactured", "received", "manufactured"],
                "timestamp": [
                    "2025-01-03 00:00:00",
                    "2025-01-01 00:00:00",
                    "2025-01-02 00:00:00",
                    "2025-01-01 00:00:00",
                ],
                "node_id": ["P001", "M002", "D001", "M001"],
                "related_node_id": ["", "", "M002", ""],
                "shipment_id": ["SHP3", "SHP1", "SHP2", "SHP4"],
                "scan_count": [1, 1, 1, 1],
                "temperature_c": [22.0, 21.0, 20.0, 19.0],
                "notes": ["ignore this"] * 4,
            }
        ),
        "violations": pd.DataFrame(
            {
                "violation_id": ["V1", "V2"],
                "batch_id": ["B002", "B003"],
                "node_id": ["D001", "W001"],
                "rule_name": ["missing_handover", "duplicate_serial_scan"],
                "severity": ["medium", "high"],
                "event_id": ["E2", "E9"],
                "related_event_id": ["E3", "E10"],
                "details": ["operational detail", "other detail"],
            }
        ),
        "source_suspects": pd.DataFrame(
            {
                "batch_id": ["B002", "B002", "B002", "B001"],
                "batch_risk_score": [0.95, 0.95, 0.95, 0.90],
                "rank": [2, 1, 3, 1],
                "suspect_node_id": ["W002", "D001", "D002", "D003"],
                "suspect_role": ["warehouse", "distributor", "distributor", "distributor"],
                "suspect_score": [0.70, 0.80, 0.60, 0.50],
                "on_path": [1.0, 1.0, 0.0, 1.0],
                "embedding_similarity": [0.7, 0.8, 0.6, 0.5],
                "actor_risk": [0.3, 0.4, 0.2, 0.1],
                "violation_signal": [1.0, 0.5, 0.0, 0.0],
                "path_proximity": [0.5, 1.0, 0.0, 0.2],
                "evidence_summary": ["summary 2", "summary 1", "summary 3", "summary 4"],
            }
        ),
        "nodes": pd.DataFrame(
            {
                "node_id": ["M001", "M002", "D001", "W002"],
                "role": ["manufacturer", "manufacturer", "distributor", "warehouse"],
            }
        ),
    }


def _write_inputs(tmp_path: Path) -> dict[str, pd.DataFrame]:
    inputs = _inputs()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name, df in inputs.items():
        df.to_csv(data_dir / f"{name}.csv", index=False)
    return inputs


def test_top_risk_flagged_batches_are_selected_deterministically(tmp_path: Path) -> None:
    inputs = _inputs()
    selected = select_report_batches(inputs["batch_risk_scores"], _config(tmp_path), count=2)
    assert selected == ["B002", "B001"]
    assert "B003" not in selected


def test_evidence_pack_contains_required_operational_evidence(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    types = [item["evidence_type"] for item in pack["evidence_items"]]
    assert "batch_metadata" in types
    assert "risk_assessment" in types
    assert "inspection_plan" in types
    assert "timeline_summary" in types
    assert "timeline_event" in types
    assert "violation_summary" in types
    assert "custody_violation" in types
    assert "ranked_suspect" in types
    assert pack["evidence_items"][0]["facts"]["declared_manufacturer"] == "M002"
    assert pack["evidence_items"][1]["facts"]["gnn_risk_score"] == pytest.approx(0.95)
    assert pack["evidence_items"][2]["facts"]["inspection_rank"] == 1


def test_timeline_is_sorted_and_limited(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    summary = [item for item in pack["evidence_items"] if item["evidence_type"] == "timeline_summary"][0]
    timeline = [item for item in pack["evidence_items"] if item["evidence_type"] == "timeline_event"]
    assert summary["facts"]["event_count"] == len(timeline)
    assert summary["facts"]["first_event_timestamp"] == "2025-01-01 00:00:00"
    assert summary["facts"]["last_event_timestamp"] == "2025-01-02 00:00:00"
    assert [item["facts"]["event_id"] for item in timeline] == ["E1", "E2"]
    assert len(timeline) == 2


def test_violations_are_filtered_and_no_violation_evidence_is_created(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    summary = [item for item in pack["evidence_items"] if item["evidence_type"] == "violation_summary"][0]
    violations = [item for item in pack["evidence_items"] if item["evidence_type"] == "custody_violation"]
    assert summary["facts"]["violation_count"] == len(violations)
    assert summary["facts"]["counts_by_rule"] == {"missing_handover": 1}
    assert summary["facts"]["counts_by_severity"] == {"medium": 1}
    assert len(violations) == 1
    assert violations[0]["facts"]["rule_name"] == "missing_handover"

    no_violation_pack = build_evidence_pack("B001", _inputs(), _config(tmp_path))
    no_violation_summary = [
        item for item in no_violation_pack["evidence_items"]
        if item["evidence_type"] == "violation_summary"
    ][0]
    assert no_violation_summary["facts"]["violation_count"] == 0
    assert no_violation_summary["facts"]["counts_by_rule"] == {}
    assert no_violation_summary["facts"]["counts_by_severity"] == {}
    summaries = [
        item for item in no_violation_pack["evidence_items"]
        if item["evidence_type"] == "custody_violation_summary"
    ]
    assert summaries[0]["facts"]["statement"] == "no custody-rule violations were recorded for this batch"


def test_suspects_are_sorted_and_limited(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    suspects = [item for item in pack["evidence_items"] if item["evidence_type"] == "ranked_suspect"]
    assert [item["facts"]["rank"] for item in suspects] == [1, 2]
    assert [item["facts"]["suspect_node_id"] for item in suspects] == ["D001", "W002"]


def test_evidence_ids_are_unique_and_sequential(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    ids = [item["evidence_id"] for item in pack["evidence_items"]]
    assert len(ids) == len(set(ids))
    assert ids == [f"E{i}" for i in range(1, len(ids) + 1)]


def test_evidence_validation_rejects_nan_and_bad_risk(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    pack["evidence_items"][1]["facts"]["gnn_risk_score"] = np.nan
    with pytest.raises(ValueError, match="NaN|Infinity"):
        validate_evidence_pack(pack)

    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    pack["evidence_items"][1]["facts"]["gnn_risk_score"] = 1.5
    with pytest.raises(ValueError, match="Risk score"):
        validate_evidence_pack(pack)


@pytest.mark.parametrize("field", ["batch_authenticity", "true_source_node_id", "attack_types"])
def test_recursive_banned_field_detection(field: str, tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    pack["evidence_items"][0]["facts"][field] = "forbidden"
    with pytest.raises(ValueError, match=field):
        validate_evidence_pack(pack)


def test_evidence_pack_rejects_label_file_sources(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    pack["evidence_items"][0]["source"] = "data/labels_batches.csv"
    with pytest.raises(ValueError, match="not allowed"):
        validate_evidence_pack(pack)


def test_template_report_structure_citations_and_consumer_summary(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    report = render_template_report(pack)
    valid_ids = {item["evidence_id"] for item in pack["evidence_items"]}
    ok, errors = validate_report_structure(report, valid_ids)
    assert ok, errors
    for heading in [
        "# Pharmaceutical Supply Chain Investigation Report",
        "## Batch Reference",
        "## Summary",
        "## Timeline",
        "## Findings",
        "## Probable Source",
        "## Recommended Action",
        "## Consumer Summary",
    ]:
        assert heading in report
    assert report.count("## Consumer Summary") == 1
    assert len(report.split("## Consumer Summary", 1)[1].strip().splitlines()) == 3


def test_template_aggregate_counts_cite_summary_evidence(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    report = render_template_report(pack)
    timeline_summary_id = get_evidence_id_by_type(pack, "timeline_summary")
    violation_summary_id = get_evidence_id_by_type(pack, "violation_summary")
    metadata_id = get_evidence_id_by_type(pack, "batch_metadata")
    assert f"The evidence pack records 2 timeline events for this batch. [{timeline_summary_id}]" in report
    assert f"The evidence pack records 1 custody-rule violations for this batch. [{violation_summary_id}]" in report
    consumer_sentence = (
        f"The custody timeline contains 2 recorded events and 1 recorded custody-rule violations. "
        f"[{timeline_summary_id}][{violation_summary_id}]"
    )
    assert consumer_sentence in report
    assert f"2 timeline events for this batch. [{metadata_id}]" not in report


def test_individual_timeline_and_violation_bullets_keep_detail_citations(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    report = render_template_report(pack)
    timeline_items = [item for item in pack["evidence_items"] if item["evidence_type"] == "timeline_event"]
    violation_items = [item for item in pack["evidence_items"] if item["evidence_type"] == "custody_violation"]
    assert f"Event E1 recorded manufactured" in report
    assert f"[{timeline_items[0]['evidence_id']}]" in report
    assert "Custody rule missing_handover recorded severity medium" in report
    assert f"[{violation_items[0]['evidence_id']}]" in report


def test_template_output_is_deterministic(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    assert render_template_report(pack) == render_template_report(pack)


def test_report_structure_rejects_unknown_tags_missing_heading_and_certainty(tmp_path: Path) -> None:
    pack = build_evidence_pack("B002", _inputs(), _config(tmp_path))
    report = render_template_report(pack)
    valid_ids = {item["evidence_id"] for item in pack["evidence_items"]}
    ok, errors = validate_report_structure(report.replace("[E1]", "[E999]", 1), valid_ids)
    assert not ok
    assert any("unknown" in error.lower() for error in errors)

    ok, errors = validate_report_structure(report.replace("## Findings", ""), valid_ids)
    assert not ok
    assert any("Missing required heading" in error for error in errors)

    ok, errors = validate_report_structure(report + "\nThe batch is confirmed counterfeit. [E1]\n", valid_ids)
    assert not ok
    assert any("confirmed counterfeit" in error for error in errors)


def test_structurally_invalid_llm_output_falls_back_to_template(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class FakeClient:
        def __init__(self, config: dict) -> None:
            self.config = config

        def generate(self, system_prompt: str, user_prompt: str, template_fallback: str) -> LLMResponse:
            return LLMResponse(
                text="Bad report with unknown tag. [E999]",
                requested_mode="openai_compatible",
                used_mode="openai_compatible",
                fallback_used=False,
                attempts=1,
                error_message=None,
                latency_seconds=0.0,
            )

    monkeypatch.setattr("src.genai.reports.GroundedLLMClient", FakeClient)
    result = generate_report_for_batch("B002", _config(tmp_path, mode="openai_compatible"), _inputs())
    assert result["used_mode"] == "template"
    assert result["llm_fallback_used"] is False
    assert result["structural_fallback_used"] is True
    assert "# Pharmaceutical Supply Chain Investigation Report" in result["report_text"]


def test_provider_failure_falls_back_through_llm_client(tmp_path: Path) -> None:
    result = generate_report_for_batch("B002", _config(tmp_path, mode="openai_compatible"), _inputs())
    assert result["used_mode"] == "template"
    assert result["llm_fallback_used"] is True
    assert result["structural_fallback_used"] is False


def test_run_generation_writes_manifest_summary_and_reports(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    result = run_report_generation(_config(tmp_path, report_count=2))
    manifest = result["manifest"]
    assert len(manifest) == 2
    assert result["selected_batch_ids"] == ["B002", "B001"]
    assert {"batch_authenticity", "true_source_node_id", "attack_types"}.isdisjoint(manifest.columns)
    for path_column in ["report_path", "evidence_path", "consumer_summary_path"]:
        assert all(Path(path).exists() for path in manifest[path_column])
    summary_text = Path(result["summary_path"]).read_text(encoding="utf-8")
    assert "NaN" not in summary_text
    assert "Infinity" not in summary_text
    summary = json.loads(summary_text)
    assert summary["report_count"] == 2
    assert summary["successful_report_count"] == 2
    assert summary["quality_checks"]["ground_truth_files_read"] is False
    assert summary["quality_checks"]["attack_manifest_read"] is False
    assert summary["day14_consistency_evaluation_pending"] is True


def test_generate_report_for_batch_works_for_one_batch(tmp_path: Path) -> None:
    result = generate_report_for_batch("B002", _config(tmp_path), _inputs())
    assert result["batch_id"] == "B002"
    assert Path(result["report_path"]).exists()
    assert Path(result["evidence_path"]).exists()
    assert Path(result["consumer_summary_path"]).exists()
    assert len(result["consumer_summary"].strip().splitlines()) == 3


def test_ground_truth_files_are_not_required(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    data_dir = tmp_path / "data"
    assert not (data_dir / "attack_manifest.csv").exists()
    assert not (data_dir / "labels_batches.csv").exists()
    assert not (data_dir / "labels_nodes.csv").exists()
    assert not (data_dir / "labels_edges.csv").exists()
    result = run_report_generation(_config(tmp_path, report_count=1))
    assert result["summary"]["quality_checks"]["ground_truth_files_read"] is False
    assert result["summary"]["quality_checks"]["attack_manifest_read"] is False
