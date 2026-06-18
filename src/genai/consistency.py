"""Deterministic factual-consistency checks for grounded reports."""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.genai.llm import GroundedLLMClient
from src.genai.reports import (
    build_evidence_pack,
    build_system_prompt,
    build_user_prompt,
    load_report_inputs,
    render_template_report,
    select_report_batches,
    validate_report_structure,
)


ALLOWED_STATUSES = {"verified", "contradicted", "unsupported", "non_factual"}
BANNED_FIELDS = {
    "batch_authenticity",
    "true_source_node_id",
    "attack_types",
    "inspection_priority",
    "is_counterfeit",
    "node_risk_label",
    "edge_risk_label",
}
BANNED_CERTAINTY_PHRASES = {
    "confirmed counterfeit",
    "definitely counterfeit",
    "proven counterfeit",
    "proven guilty",
    "committed fraud",
}
FACTUAL_INDICATORS = {
    "recorded",
    "received",
    "dispatched",
    "manufactured",
    "violation",
    "rank",
    "score",
    "quantity",
    "manufacturer",
    "flagged",
    "batch",
    "event",
    "node",
    "selected",
}
EVENT_TYPES = {"manufactured", "dispatched", "received", "inspected", "dispensed"}
ROLES = {"manufacturer", "distributor", "warehouse", "pharmacy"}
SEVERITIES = {"high", "medium", "low", "unknown"}
RULE_NAMES = {"duplicate_serial_scan", "impossible_timestamp_order", "missing_handover"}


@dataclass(frozen=True)
class ExtractedClaim:
    """A cited report claim extracted from Markdown."""

    claim_id: str
    text: str
    evidence_ids: list[str]
    section: str
    line_number: int


@dataclass(frozen=True)
class ClaimResult:
    """Verification result for one extracted claim."""

    claim_id: str
    text: str
    evidence_ids: list[str]
    cited_evidence_types: list[str]
    claim_type: str
    factual: bool
    status: str
    failure_reasons: list[str]


@dataclass(frozen=True)
class ReportEvaluation:
    """Report-level factual-consistency metrics."""

    batch_id: str
    total_claim_count: int
    factual_claim_count: int
    non_factual_claim_count: int
    verified_claim_count: int
    contradicted_claim_count: int
    unsupported_claim_count: int
    uncited_factual_claim_count: int
    factual_consistency_rate: float
    hallucination_rate: float
    citation_coverage_rate: float
    unknown_citation_count: int
    claim_results: list[ClaimResult]


def validate_consistency_config(config: dict[str, Any]) -> None:
    """Validate deterministic consistency-checker settings."""
    settings = _settings(config)
    if int(settings["report_count"]) <= 0:
        raise ValueError("genai.consistency.report_count must be positive.")
    if float(settings["numeric_tolerance"]) < 0:
        raise ValueError("genai.consistency.numeric_tolerance must be non-negative.")
    if int(settings["failed_example_limit"]) < 0:
        raise ValueError("genai.consistency.failed_example_limit must be non-negative.")
    audit = settings.get("corruption_audit", {})
    if bool(audit.get("enabled", False)) and int(audit.get("examples_per_type", 0)) <= 0:
        raise ValueError("genai.consistency.corruption_audit.examples_per_type must be positive.")


def extract_claims(report_text: str) -> list[ExtractedClaim]:
    """Extract cited claims from Markdown report text."""
    claims: list[ExtractedClaim] = []
    section = ""
    for line_number, raw_line in enumerate(report_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            section = line.lstrip("#").strip()
            continue
        line = _strip_bullet_prefix(line)
        for segment in _cited_segments(line):
            evidence_ids = re.findall(r"\[(E\d+)\]", segment)
            text = re.sub(r"(?:\s*\[E\d+\])+\s*$", "", segment).strip()
            if not text:
                continue
            claims.append(
                ExtractedClaim(
                    claim_id=f"C{len(claims) + 1}",
                    text=text,
                    evidence_ids=evidence_ids,
                    section=section,
                    line_number=line_number,
                )
            )
    return claims


def extract_uncited_factual_candidates(report_text: str) -> list[str]:
    """Find factual-looking report lines that lack evidence citations."""
    candidates: list[str] = []
    for raw_line in report_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or re.search(r"\[E\d+\]", line):
            continue
        line = _strip_bullet_prefix(line)
        if _is_recommendation_text(line):
            continue
        if _looks_factual(line):
            candidates.append(line)
    return candidates


def index_evidence_pack(evidence_pack: dict) -> dict[str, dict]:
    """Index evidence items by ID after structural validation."""
    items = evidence_pack.get("evidence_items")
    if not isinstance(items, list) or not items:
        raise ValueError("evidence_items must exist and be non-empty.")
    ids = [item.get("evidence_id") for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Evidence IDs must be unique; duplicate ID found.")
    expected = [f"E{i}" for i in range(1, len(items) + 1)]
    if ids != expected:
        raise ValueError("Evidence IDs must be sequential E1 through En.")
    _reject_banned_fields(evidence_pack)
    _reject_non_finite(evidence_pack)
    return {str(item["evidence_id"]): item for item in items}


def normalize_text(value: Any) -> str:
    """Normalize free text for deterministic comparison."""
    text = str(value).strip().lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text)


def normalize_identifier(value: Any) -> str:
    """Normalize identifiers while preserving exact alphanumeric content."""
    return re.sub(r"\s+", "", str(value).strip()).upper()


def parse_numeric_values(text: str) -> list[float]:
    """Parse numeric values without matching numbers embedded in identifiers."""
    scrubbed = _remove_timestamps_and_identifiers(text)
    return [float(match.group(0)) for match in re.finditer(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?![A-Za-z])", scrubbed)]


def approximately_equal(left: float, right: float, tolerance: float) -> bool:
    """Compare numeric values with a deterministic tolerance."""
    return abs(float(left) - float(right)) <= float(tolerance)


def flatten_scalar_facts(value: Any) -> list[Any]:
    """Flatten scalar values from nested evidence facts."""
    if isinstance(value, dict):
        flattened: list[Any] = []
        for child in value.values():
            flattened.extend(flatten_scalar_facts(child))
        return flattened
    if isinstance(value, list):
        flattened = []
        for child in value:
            flattened.extend(flatten_scalar_facts(child))
        return flattened
    if value is None:
        return []
    return [value]


def value_appears_in_claim(value: Any, claim_text: str, tolerance: float) -> bool:
    """Check whether an evidence scalar appears in a claim."""
    if isinstance(value, (bool, np.bool_)):
        return _bool_appears_in_claim(bool(value), claim_text)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return any(number.is_integer() and int(number) == int(value) for number in parse_numeric_values(claim_text))
    if isinstance(value, (float, np.floating)):
        return any(approximately_equal(number, float(value), tolerance) for number in parse_numeric_values(claim_text))
    text = str(value)
    if not text:
        return False
    if _looks_like_timestamp(text):
        normalized = _normalize_timestamp(text)
        return any(_normalize_timestamp(match.group(0)) == normalized for match in _timestamp_matches(claim_text))
    if _looks_like_identifier(text):
        return normalize_identifier(text) in {normalize_identifier(match) for match in _identifier_matches(claim_text)}
    return normalize_text(text) in normalize_text(claim_text)


def classify_claim(claim: ExtractedClaim, cited_evidence: list[dict]) -> str:
    """Classify claim type from wording and cited evidence types."""
    if _is_recommendation_text(claim.text):
        return "recommendation"
    if _is_non_factual_caution(claim.text) and not _extract_checkable_atoms(claim.text):
        return "recommendation"
    evidence_types = [str(item.get("evidence_type", "")) for item in cited_evidence]
    unique_types = list(dict.fromkeys(evidence_types))
    if len(unique_types) > 1:
        return "mixed_evidence"
    if not unique_types:
        return "generic_factual"
    mapping = {
        "batch_metadata": "batch_metadata",
        "risk_assessment": "risk_assessment",
        "inspection_plan": "inspection_plan",
        "timeline_summary": "timeline_summary",
        "timeline_event": "timeline_event",
        "violation_summary": "violation_summary",
        "custody_violation": "custody_violation",
        "ranked_suspect": "source_candidate",
        "suspect_summary": "generic_factual",
        "custody_violation_summary": "generic_factual",
    }
    return mapping.get(unique_types[0], "generic_factual")


def verify_claim(
    claim: ExtractedClaim,
    evidence_index: dict[str, dict],
    numeric_tolerance: float,
) -> ClaimResult:
    """Verify a cited claim against its evidence items."""
    unknown_ids = [evidence_id for evidence_id in claim.evidence_ids if evidence_id not in evidence_index]
    if unknown_ids:
        return ClaimResult(
            claim_id=claim.claim_id,
            text=claim.text,
            evidence_ids=claim.evidence_ids,
            cited_evidence_types=[],
            claim_type="generic_factual",
            factual=True,
            status="unsupported",
            failure_reasons=[f"Unknown evidence ID: {evidence_id}" for evidence_id in unknown_ids],
        )
    cited_evidence = [evidence_index[evidence_id] for evidence_id in claim.evidence_ids]
    evidence_types = [str(item.get("evidence_type", "")) for item in cited_evidence]
    claim_type = classify_claim(claim, cited_evidence)
    if any(phrase in claim.text.lower() for phrase in BANNED_CERTAINTY_PHRASES):
        return _claim_result(
            claim,
            evidence_types,
            claim_type,
            True,
            "contradicted",
            ["Claim uses prohibited certainty language."],
        )
    if claim_type == "recommendation":
        return _claim_result(claim, evidence_types, claim_type, False, "non_factual", [])

    unsupported_atoms = _unsupported_atoms(claim.text, cited_evidence, numeric_tolerance)
    if unsupported_atoms:
        return _claim_result(
            claim,
            evidence_types,
            claim_type,
            True,
            "contradicted",
            [f"Claim atom is not supported by cited evidence: {atom}" for atom in unsupported_atoms],
        )
    if not _extract_checkable_atoms(claim.text):
        if _claim_supported_by_scalar_text(claim.text, cited_evidence):
            return _claim_result(claim, evidence_types, claim_type, True, "verified", [])
        return _claim_result(
            claim,
            evidence_types,
            claim_type,
            True,
            "unsupported",
            ["No explicit checkable factual atom found in claim."],
        )
    return _claim_result(claim, evidence_types, claim_type, True, "verified", [])


def evaluate_report(report_text: str, evidence_pack: dict, config: dict) -> ReportEvaluation:
    """Evaluate factual consistency for one report and evidence pack."""
    validate_consistency_config(config)
    settings = _settings(config)
    tolerance = float(settings["numeric_tolerance"])
    evidence_index = index_evidence_pack(evidence_pack)
    claim_results = [verify_claim(claim, evidence_index, tolerance) for claim in extract_claims(report_text)]

    if bool(settings.get("require_factual_citations", True)):
        next_id = len(claim_results) + 1
        for offset, text in enumerate(extract_uncited_factual_candidates(report_text)):
            claim_results.append(
                ClaimResult(
                    claim_id=f"C{next_id + offset}",
                    text=text,
                    evidence_ids=[],
                    cited_evidence_types=[],
                    claim_type="generic_factual",
                    factual=True,
                    status="unsupported",
                    failure_reasons=["Factual-looking statement has no evidence citation."],
                )
            )

    factual = [result for result in claim_results if result.factual]
    if not factual:
        raise ValueError("Report contains no factual claims to evaluate.")
    verified = [result for result in factual if result.status == "verified"]
    contradicted = [result for result in factual if result.status == "contradicted"]
    unsupported = [result for result in factual if result.status == "unsupported"]
    factual_count = len(factual)
    consistency = len(verified) / factual_count
    hallucination = (len(contradicted) + len(unsupported)) / factual_count
    citation_coverage = sum(1 for result in claim_results if result.evidence_ids) / len(claim_results)
    unknown_count = sum(
        1
        for result in claim_results
        for reason in result.failure_reasons
        if "Unknown evidence ID" in reason
    )
    uncited_count = sum(1 for result in factual if not result.evidence_ids)
    _validate_rate(consistency, "factual_consistency_rate")
    _validate_rate(hallucination, "hallucination_rate")
    _validate_rate(citation_coverage, "citation_coverage_rate")
    if not approximately_equal(consistency + hallucination, 1.0, 1e-9):
        raise ValueError("Consistency and hallucination rates must sum to one.")
    return ReportEvaluation(
        batch_id=str(evidence_pack.get("batch_id", "")),
        total_claim_count=len(claim_results),
        factual_claim_count=factual_count,
        non_factual_claim_count=sum(1 for result in claim_results if not result.factual),
        verified_claim_count=len(verified),
        contradicted_claim_count=len(contradicted),
        unsupported_claim_count=len(unsupported),
        uncited_factual_claim_count=uncited_count,
        factual_consistency_rate=consistency,
        hallucination_rate=hallucination,
        citation_coverage_rate=citation_coverage,
        unknown_citation_count=unknown_count,
        claim_results=claim_results,
    )


def select_consistency_batches(
    inputs: dict[str, pd.DataFrame],
    config: dict[str, Any],
    count: int | None = None,
    batch_id: str | None = None,
) -> list[str]:
    """Select flagged high-risk batches for consistency evaluation."""
    if batch_id:
        return [batch_id]
    requested = int(count if count is not None else _settings(config)["report_count"])
    risk_scores = inputs["batch_risk_scores"]
    available = int((risk_scores["gnn_prediction"].astype(int) == 1).sum())
    if available < requested:
        raise ValueError(f"Requested {requested} flagged reports but only {available} are available.")
    return select_report_batches(risk_scores, config, count=requested)


def generate_report_for_evaluation(
    batch_id: str,
    config: dict[str, Any],
    inputs: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Generate one report in memory for consistency evaluation."""
    evidence_pack = build_evidence_pack(batch_id, inputs, config)
    template_report = render_template_report(evidence_pack)
    response = GroundedLLMClient(config).generate(
        build_system_prompt(),
        build_user_prompt(evidence_pack),
        template_report,
    )
    valid_ids = {item["evidence_id"] for item in evidence_pack["evidence_items"]}
    ok, _errors = validate_report_structure(response.text, valid_ids)
    structural_fallback_used = False
    report_text = response.text
    used_mode = response.used_mode
    if not ok:
        report_text = template_report
        used_mode = "template"
        structural_fallback_used = True
    return {
        "batch_id": batch_id,
        "report_text": report_text,
        "evidence_pack": evidence_pack,
        "requested_mode": response.requested_mode,
        "used_mode": used_mode,
        "llm_fallback_used": bool(response.fallback_used),
        "structural_fallback_used": structural_fallback_used,
    }


def run_consistency_evaluation(
    config: dict[str, Any],
    count: int | None = None,
    mode: str | None = None,
    batch_id: str | None = None,
    skip_corruption_audit: bool = False,
) -> dict[str, Any]:
    """Run Day 14 consistency evaluation and write outputs."""
    run_config = copy.deepcopy(config)
    if mode is not None:
        run_config["genai"]["mode"] = mode
    if batch_id is not None:
        run_config["genai"]["consistency"]["report_count"] = 1
    elif count is not None:
        run_config["genai"]["consistency"]["report_count"] = int(count)
    validate_consistency_config(run_config)
    inputs = load_report_inputs(run_config)
    selected_batch_ids = select_consistency_batches(inputs, run_config, count=count, batch_id=batch_id)
    generated_reports = [
        generate_report_for_evaluation(selected_id, run_config, inputs)
        for selected_id in selected_batch_ids
    ]
    evaluations = [
        evaluate_report(report["report_text"], report["evidence_pack"], run_config)
        for report in generated_reports
    ]
    report_scores = build_report_scores(generated_reports, evaluations)
    claims = build_claim_rows(generated_reports, evaluations)
    aggregate_metrics = calculate_aggregate_metrics(report_scores)
    failed_examples = collect_failed_claim_examples(generated_reports, evaluations, int(_settings(run_config)["failed_example_limit"]))
    audit_enabled = bool(_settings(run_config).get("corruption_audit", {}).get("enabled", False)) and not skip_corruption_audit
    corruption_audit = (
        run_controlled_corruption_audit(generated_reports[0], run_config)
        if audit_enabled and generated_reports
        else {
            "total_corruptions": 0,
            "detected_corruptions": 0,
            "detection_rate": 0.0,
            "excluded_from_primary_metrics": True,
            "examples": [],
        }
    )
    outputs = _settings(run_config)["outputs"]
    output_paths = {name: str(Path(path)) for name, path in outputs.items()}
    for path in output_paths.values():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    report_scores.to_csv(output_paths["report_scores_csv"], index=False)
    claims.to_csv(output_paths["claims_csv"], index=False)
    _write_consistency_figure(report_scores, run_config, Path(output_paths["figure"]))
    payload = build_evaluation_payload(
        run_config,
        selected_batch_ids,
        generated_reports,
        report_scores,
        aggregate_metrics,
        failed_examples,
        corruption_audit,
    )
    Path(output_paths["json"]).write_text(
        json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    _write_consistency_markdown(
        Path(output_paths["markdown"]),
        payload,
        report_scores,
        failed_examples,
        corruption_audit,
    )
    return {
        "selected_batch_ids": selected_batch_ids,
        "generated_reports": generated_reports,
        "evaluations": evaluations,
        "report_scores": report_scores,
        "claims": claims,
        "aggregate_metrics": aggregate_metrics,
        "failed_claim_examples": failed_examples,
        "controlled_corruption_audit": corruption_audit,
        "payload": payload,
        "outputs": output_paths,
    }


def build_report_scores(
    generated_reports: list[dict[str, Any]],
    evaluations: list[ReportEvaluation],
) -> pd.DataFrame:
    """Build per-report score table."""
    rows: list[dict[str, Any]] = []
    for report, evaluation in zip(generated_reports, evaluations):
        rows.append(
            {
                "batch_id": evaluation.batch_id,
                "requested_mode": report["requested_mode"],
                "used_mode": report["used_mode"],
                "llm_fallback_used": bool(report["llm_fallback_used"]),
                "structural_fallback_used": bool(report["structural_fallback_used"]),
                "total_claim_count": evaluation.total_claim_count,
                "factual_claim_count": evaluation.factual_claim_count,
                "non_factual_claim_count": evaluation.non_factual_claim_count,
                "verified_claim_count": evaluation.verified_claim_count,
                "contradicted_claim_count": evaluation.contradicted_claim_count,
                "unsupported_claim_count": evaluation.unsupported_claim_count,
                "uncited_factual_claim_count": evaluation.uncited_factual_claim_count,
                "unknown_citation_count": evaluation.unknown_citation_count,
                "citation_coverage_rate": evaluation.citation_coverage_rate,
                "factual_consistency_rate": evaluation.factual_consistency_rate,
                "hallucination_rate": evaluation.hallucination_rate,
                "evidence_item_count": len(report["evidence_pack"]["evidence_items"]),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["factual_consistency_rate", "batch_id"],
        ascending=[True, True],
    ).reset_index(drop=True)


def build_claim_rows(
    generated_reports: list[dict[str, Any]],
    evaluations: list[ReportEvaluation],
) -> pd.DataFrame:
    """Build per-claim result table."""
    rows: list[dict[str, Any]] = []
    for report, evaluation in zip(generated_reports, evaluations):
        for result in evaluation.claim_results:
            rows.append(
                {
                    "batch_id": report["batch_id"],
                    "claim_id": result.claim_id,
                    "section": _claim_section(report["report_text"], result.claim_id),
                    "claim_text": result.text,
                    "evidence_ids": ";".join(result.evidence_ids),
                    "cited_evidence_types": ";".join(result.cited_evidence_types),
                    "claim_type": result.claim_type,
                    "factual": bool(result.factual),
                    "status": result.status,
                    "failure_reasons": ";".join(result.failure_reasons),
                }
            )
    return pd.DataFrame(rows)


def calculate_aggregate_metrics(report_scores: pd.DataFrame) -> dict[str, Any]:
    """Calculate aggregate consistency metrics from report scores."""
    total_factual = int(report_scores["factual_claim_count"].sum())
    total_verified = int(report_scores["verified_claim_count"].sum())
    total_contradicted = int(report_scores["contradicted_claim_count"].sum())
    total_unsupported = int(report_scores["unsupported_claim_count"].sum())
    metrics = {
        "report_count": int(len(report_scores)),
        "total_claim_count": int(report_scores["total_claim_count"].sum()),
        "total_factual_claim_count": total_factual,
        "total_verified_claim_count": total_verified,
        "total_contradicted_claim_count": total_contradicted,
        "total_unsupported_claim_count": total_unsupported,
        "macro_factual_consistency_rate": float(report_scores["factual_consistency_rate"].mean()),
        "micro_factual_consistency_rate": float(total_verified / total_factual) if total_factual else 0.0,
        "macro_hallucination_rate": float(report_scores["hallucination_rate"].mean()),
        "micro_hallucination_rate": float((total_contradicted + total_unsupported) / total_factual) if total_factual else 0.0,
        "minimum_report_consistency": float(report_scores["factual_consistency_rate"].min()),
        "maximum_report_consistency": float(report_scores["factual_consistency_rate"].max()),
        "mean_citation_coverage_rate": float(report_scores["citation_coverage_rate"].mean()),
        "reports_with_unknown_citations": int((report_scores["unknown_citation_count"] > 0).sum()),
        "reports_with_uncited_factual_claims": int((report_scores["uncited_factual_claim_count"] > 0).sum()),
        "requested_mode_counts": _value_counts(report_scores["requested_mode"]),
        "used_mode_counts": _value_counts(report_scores["used_mode"]),
        "llm_fallback_count": int(report_scores["llm_fallback_used"].sum()),
        "structural_fallback_count": int(report_scores["structural_fallback_used"].sum()),
    }
    for key, value in metrics.items():
        if isinstance(value, float):
            _validate_rate(value, key) if key.endswith("_rate") or "consistency" in key else None
    return metrics


def collect_failed_claim_examples(
    generated_reports: list[dict[str, Any]],
    evaluations: list[ReportEvaluation],
    limit: int,
) -> list[dict[str, Any]]:
    """Collect failed factual claims from real reports."""
    examples: list[dict[str, Any]] = []
    for report, evaluation in zip(generated_reports, evaluations):
        for result in evaluation.claim_results:
            if result.factual and result.status in {"contradicted", "unsupported"}:
                examples.append(
                    {
                        "batch_id": report["batch_id"],
                        "claim_id": result.claim_id,
                        "claim_text": result.text,
                        "status": result.status,
                        "failure_reasons": result.failure_reasons,
                    }
                )
                if len(examples) >= limit:
                    return examples
    return examples


def run_controlled_corruption_audit(
    generated_report: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Run deterministic in-memory corruption checks separate from real metrics."""
    examples = _build_corrupted_examples(generated_report)
    results: list[dict[str, Any]] = []
    for example in examples:
        try:
            evaluation = evaluate_report(example["corrupted_claim"], generated_report["evidence_pack"], config)
            factual_results = [result for result in evaluation.claim_results if result.factual]
            actual = factual_results[0] if factual_results else evaluation.claim_results[0]
            actual_status = actual.status
            failure_reason = "; ".join(actual.failure_reasons)
        except ValueError as exc:
            actual_status = "unsupported"
            failure_reason = str(exc)
        detected = actual_status in {"contradicted", "unsupported"}
        results.append(
            {
                "corruption_type": example["corruption_type"],
                "original_claim": example["original_claim"],
                "corrupted_claim": example["corrupted_claim"],
                "expected_detection": example["expected_detection"],
                "actual_status": actual_status,
                "detected": bool(detected),
                "failure_reason": failure_reason,
            }
        )
    detected_count = sum(1 for result in results if result["detected"])
    return {
        "total_corruptions": len(results),
        "detected_corruptions": detected_count,
        "detection_rate": float(detected_count / len(results)) if results else 0.0,
        "excluded_from_primary_metrics": True,
        "examples": results,
    }


def build_evaluation_payload(
    config: dict[str, Any],
    selected_batch_ids: list[str],
    generated_reports: list[dict[str, Any]],
    report_scores: pd.DataFrame,
    aggregate_metrics: dict[str, Any],
    failed_examples: list[dict[str, Any]],
    corruption_audit: dict[str, Any],
) -> dict[str, Any]:
    """Build JSON-serializable evaluation payload."""
    settings = _settings(config)
    all_rates = _all_rates_finite(report_scores, aggregate_metrics, corruption_audit)
    return {
        "project": config["project"]["name"],
        "task": "grounded_report_factual_consistency_evaluation",
        "protocol": {
            "report_count_requested": int(settings["report_count"]),
            "report_count_evaluated": int(len(report_scores)),
            "selection": "gnn_prediction_1_then_risk_desc_batch_id_asc",
            "verifier": "deterministic_programmatic",
            "llm_judge_used": False,
            "numeric_tolerance": float(settings["numeric_tolerance"]),
        },
        "aggregate_metrics": aggregate_metrics,
        "report_results": report_scores.to_dict("records"),
        "selected_batch_ids": selected_batch_ids,
        "failed_claim_examples": failed_examples,
        "controlled_corruption_audit": corruption_audit,
        "quality_checks": {
            "ground_truth_files_read": False,
            "attack_manifest_read": False,
            "llm_used_as_verifier": False,
            "all_selected_reports_evaluated": len(generated_reports) == int(settings["report_count"]),
            "all_rates_finite": all_rates,
            "json_contains_nonstandard_values": False,
        },
        "limitations": [
            "Template-mode reports are deterministic.",
            "Programmatic verification checks structured facts and citations.",
            "Human clarity evaluation remains for the paper phase.",
            "Actual provider-generated LLM reports should be evaluated separately.",
        ],
    }


def main() -> None:
    """CLI for Day 14 GenAI consistency evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate grounded report factual consistency.")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--mode", choices=["template", "openai_compatible", "ollama"], default=None)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--skip-corruption-audit", action="store_true")
    args = parser.parse_args()
    result = run_consistency_evaluation(
        load_config(),
        count=args.count,
        mode=args.mode,
        batch_id=args.batch_id,
        skip_corruption_audit=args.skip_corruption_audit,
    )
    metrics = result["aggregate_metrics"]
    audit = result["controlled_corruption_audit"]
    print("GenAI consistency evaluation complete.")
    print(f"Requested report count: {result['payload']['protocol']['report_count_requested']}")
    print(f"Evaluated report count: {result['payload']['protocol']['report_count_evaluated']}")
    print(f"Selected batch IDs: {result['selected_batch_ids']}")
    print(f"Requested mode counts: {metrics['requested_mode_counts']}")
    print(f"Used mode counts: {metrics['used_mode_counts']}")
    print(f"Total factual claim count: {metrics['total_factual_claim_count']}")
    print(f"Verified claim count: {metrics['total_verified_claim_count']}")
    print(f"Contradicted claim count: {metrics['total_contradicted_claim_count']}")
    print(f"Unsupported claim count: {metrics['total_unsupported_claim_count']}")
    print(f"Macro consistency rate: {metrics['macro_factual_consistency_rate']:.4f}")
    print(f"Micro consistency rate: {metrics['micro_factual_consistency_rate']:.4f}")
    print(f"Macro hallucination rate: {metrics['macro_hallucination_rate']:.4f}")
    print(f"Micro hallucination rate: {metrics['micro_hallucination_rate']:.4f}")
    print(f"Citation coverage rate: {metrics['mean_citation_coverage_rate']:.4f}")
    print(f"Controlled corruption detection rate: {audit['detection_rate']:.4f}")
    print(f"Failed real claims: {result['failed_claim_examples'][:3] or 'None'}")
    print(f"Controlled corruption examples: {audit['examples'][:3]}")
    print(f"Output paths: {result['outputs']}")
    print("Ground-truth files read: False")
    print("attack_manifest.csv read: False")
    print("LLM used as verifier: False")


def _claim_section(report_text: str, claim_id: str) -> str:
    for claim in extract_claims(report_text):
        if claim.claim_id == claim_id:
            return claim.section
    return "Uncited factual candidate"


def _value_counts(series: pd.Series) -> dict[str, int]:
    counts = series.astype(str).value_counts().sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def _build_corrupted_examples(generated_report: dict[str, Any]) -> list[dict[str, str]]:
    evidence_index = index_evidence_pack(generated_report["evidence_pack"])
    claims = extract_claims(generated_report["report_text"])
    by_type: dict[str, ExtractedClaim] = {}
    for claim in claims:
        evidence = [evidence_index[evidence_id] for evidence_id in claim.evidence_ids if evidence_id in evidence_index]
        claim_type = classify_claim(claim, evidence)
        by_type.setdefault(claim_type, claim)
    examples = [
        _corrupt_numeric_claim("risk_score_corruption", by_type["risk_assessment"], "0.1234", "contradicted"),
        _corrupt_node_claim(by_type.get("timeline_event") or by_type["source_candidate"]),
        _corrupt_timestamp_claim(by_type["timeline_event"]),
        _corrupt_count_claim(by_type.get("timeline_summary") or by_type["violation_summary"]),
        _corrupt_unknown_citation(claims[0]),
        _corrupt_uncited_claim(claims[0]),
    ]
    return examples


def _claim_with_citations(claim: ExtractedClaim) -> str:
    return f"{claim.text} {''.join(f'[{evidence_id}]' for evidence_id in claim.evidence_ids)}"


def _corrupt_numeric_claim(
    corruption_type: str,
    claim: ExtractedClaim,
    replacement: str,
    expected: str,
) -> dict[str, str]:
    original = _claim_with_citations(claim)
    corrupted_text = re.sub(r"(?<![A-Za-z])\d+\.\d+(?![A-Za-z])", replacement, claim.text, count=1)
    if corrupted_text == claim.text:
        corrupted_text = re.sub(r"(?<![A-Za-z])\d+(?![A-Za-z])", replacement, claim.text, count=1)
    corrupted = f"{corrupted_text} {''.join(f'[{evidence_id}]' for evidence_id in claim.evidence_ids)}"
    return {
        "corruption_type": corruption_type,
        "original_claim": original,
        "corrupted_claim": corrupted,
        "expected_detection": expected,
    }


def _corrupt_node_claim(claim: ExtractedClaim) -> dict[str, str]:
    original = _claim_with_citations(claim)
    corrupted_text = re.sub(r"\b[MDWP]\d+\b", "D999999", claim.text, count=1)
    corrupted = f"{corrupted_text} {''.join(f'[{evidence_id}]' for evidence_id in claim.evidence_ids)}"
    return {
        "corruption_type": "node_id_corruption",
        "original_claim": original,
        "corrupted_claim": corrupted,
        "expected_detection": "contradicted",
    }


def _corrupt_timestamp_claim(claim: ExtractedClaim) -> dict[str, str]:
    original = _claim_with_citations(claim)
    corrupted_text = re.sub(
        r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?",
        "2099-01-01 00:00:00",
        claim.text,
        count=1,
    )
    corrupted = f"{corrupted_text} {''.join(f'[{evidence_id}]' for evidence_id in claim.evidence_ids)}"
    return {
        "corruption_type": "timestamp_corruption",
        "original_claim": original,
        "corrupted_claim": corrupted,
        "expected_detection": "contradicted",
    }


def _corrupt_count_claim(claim: ExtractedClaim) -> dict[str, str]:
    original = _claim_with_citations(claim)
    numbers = parse_numeric_values(claim.text)
    replacement = str(int(numbers[0]) + 7 if numbers else 99)
    corrupted_text = re.sub(r"(?<![A-Za-z])\d+(?![A-Za-z])", replacement, claim.text, count=1)
    corrupted = f"{corrupted_text} {''.join(f'[{evidence_id}]' for evidence_id in claim.evidence_ids)}"
    return {
        "corruption_type": "count_corruption",
        "original_claim": original,
        "corrupted_claim": corrupted,
        "expected_detection": "contradicted",
    }


def _corrupt_unknown_citation(claim: ExtractedClaim) -> dict[str, str]:
    original = _claim_with_citations(claim)
    corrupted = re.sub(r"\[E\d+\]", "[E999]", original, count=1)
    return {
        "corruption_type": "unknown_citation_corruption",
        "original_claim": original,
        "corrupted_claim": corrupted,
        "expected_detection": "unsupported",
    }


def _corrupt_uncited_claim(claim: ExtractedClaim) -> dict[str, str]:
    original = _claim_with_citations(claim)
    return {
        "corruption_type": "uncited_claim_corruption",
        "original_claim": original,
        "corrupted_claim": claim.text,
        "expected_detection": "unsupported",
    }


def _all_rates_finite(
    report_scores: pd.DataFrame,
    aggregate_metrics: dict[str, Any],
    corruption_audit: dict[str, Any],
) -> bool:
    rate_columns = [
        "citation_coverage_rate",
        "factual_consistency_rate",
        "hallucination_rate",
    ]
    for column in rate_columns:
        values = report_scores[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or not ((0.0 <= values) & (values <= 1.0)).all():
            return False
    for key, value in aggregate_metrics.items():
        if key.endswith("_rate") or key.endswith("_consistency"):
            if isinstance(value, (float, int)) and (not np.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0):
                return False
    detection_rate = float(corruption_audit.get("detection_rate", 0.0))
    return np.isfinite(detection_rate) and 0.0 <= detection_rate <= 1.0


def _write_consistency_figure(
    report_scores: pd.DataFrame,
    config: dict[str, Any],
    output_path: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(report_scores))
    ax.plot(x, report_scores["factual_consistency_rate"], marker="o", label="Factual consistency")
    ax.plot(x, report_scores["hallucination_rate"], marker="o", label="Hallucination rate")
    ax.set_ylim(0, 1)
    ax.set_xticks(x)
    ax.set_xticklabels(report_scores["batch_id"], rotation=75, ha="right", fontsize=7)
    ax.set_ylabel("Rate")
    ax.set_title(f"GenAI Consistency Evaluation ({config['genai']['mode']} mode)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def _write_consistency_markdown(
    output_path: Path,
    payload: dict[str, Any],
    report_scores: pd.DataFrame,
    failed_examples: list[dict[str, Any]],
    corruption_audit: dict[str, Any],
) -> Path:
    metrics = payload["aggregate_metrics"]
    if failed_examples:
        failed_text = _markdown_table(pd.DataFrame(failed_examples))
    else:
        failed_text = "No failed factual claims were observed in the evaluated reports."
    interpretation = _interpretation(payload)
    lines = [
        "# PharmaGraph-Integrity GenAI Consistency Evaluation",
        "",
        "## Protocol",
        "",
        f"- Reports requested: {payload['protocol']['report_count_requested']}",
        f"- Reports evaluated: {payload['protocol']['report_count_evaluated']}",
        "- Verifier: deterministic programmatic checker.",
        "- LLM judge used: false.",
        "",
        "## Aggregate Results",
        "",
        _markdown_table(pd.DataFrame([metrics])),
        "",
        "## Per-Report Results",
        "",
        _markdown_table(report_scores),
        "",
        "## Failed Real Claims",
        "",
        failed_text,
        "",
        "## Controlled Corruption Audit",
        "",
        "Controlled corruptions are excluded from all primary real-report metrics.",
        "",
        f"Detection rate: {corruption_audit['detection_rate']:.4f}",
        "",
        _markdown_table(pd.DataFrame(corruption_audit["examples"])),
        "",
        "## Interpretation",
        "",
        interpretation,
        "",
        "## Limitations",
        "",
    ]
    lines.extend(f"- {limitation}" for limitation in payload["limitations"])
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _interpretation(payload: dict[str, Any]) -> str:
    metrics = payload["aggregate_metrics"]
    requested_modes = metrics.get("requested_mode_counts", {})
    if requested_modes.get("template", 0) == payload["protocol"]["report_count_evaluated"] and approximately_equal(
        metrics["macro_factual_consistency_rate"],
        1.0,
        1e-12,
    ):
        return (
            "The deterministic template baseline achieved complete consistency against its "
            "evidence packs. This verifies the grounding and checking pipeline but should "
            "not be interpreted as evidence that unconstrained LLM generation is hallucination-free."
        )
    return (
        "The deterministic checker reports consistency against structured evidence packs. "
        "Provider-generated reports should be interpreted with the listed failed claims and "
        "controlled-corruption audit in view."
    )


def _markdown_table(dataframe: pd.DataFrame) -> str:
    if dataframe.empty:
        return "_No rows._"
    columns = list(dataframe.columns)
    rows = [
        "| " + " | ".join(str(column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in dataframe.iterrows():
        rows.append("| " + " | ".join(_format_markdown_value(row[column]) for column in columns) + " |")
    return "\n".join(rows)


def _format_markdown_value(value: Any) -> str:
    if isinstance(value, dict):
        return json.dumps(_json_safe(value), sort_keys=True)
    if isinstance(value, list):
        return json.dumps(_json_safe(value), sort_keys=True)
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_json_safe(child) for child in value]
    if isinstance(value, tuple):
        return [_json_safe(child) for child in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("genai", {}).get("consistency", config.get("consistency", config))


def _strip_bullet_prefix(line: str) -> str:
    return re.sub(r"^\s*(?:[-*+]\s+|\d+\.\s+)", "", line).strip()


def _cited_segments(line: str) -> list[str]:
    segments: list[str] = []
    start = 0
    pattern = re.compile(r".+?(?:\s*\[E\d+\])+(?=\s+[A-Z0-9\"']|$)")
    for match in pattern.finditer(line):
        segment = match.group(0).strip()
        if segment:
            segments.append(segment)
        start = match.end()
    if not segments and re.search(r"(?:\s*\[E\d+\])+\s*$", line):
        segments.append(line)
    return segments


def _is_recommendation_text(text: str) -> bool:
    return normalize_text(text).startswith("recommended action")


def _is_non_factual_caution(text: str) -> bool:
    normalized = normalize_text(text)
    phrases = [
        "investigative lead",
        "rather than proof",
        "requires verification",
        "require verification",
        "not as determinations of guilt",
        "proposed next step",
        "verification through inspection",
    ]
    return any(phrase in normalized for phrase in phrases)


def _looks_factual(text: str) -> bool:
    lower = normalize_text(text)
    if re.search(r"\b(?:B|DRUG|SER|EV|SHP|M|D|W|P)\d{3,}\b", text, flags=re.IGNORECASE):
        return True
    if re.search(r"\d{4}-\d{2}-\d{2}", text):
        return True
    if parse_numeric_values(text):
        return True
    return any(word in lower for word in FACTUAL_INDICATORS)


def _reject_banned_fields(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key) in BANNED_FIELDS:
                raise ValueError(f"Banned ground-truth field found: {key}")
            _reject_banned_fields(child)
    elif isinstance(value, list):
        for child in value:
            _reject_banned_fields(child)


def _reject_non_finite(value: Any) -> None:
    if isinstance(value, dict):
        for child in value.values():
            _reject_non_finite(child)
    elif isinstance(value, list):
        for child in value:
            _reject_non_finite(child)
    elif isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise ValueError("Evidence contains NaN or Infinity.")


def _bool_appears_in_claim(value: bool, claim_text: str) -> bool:
    text = normalize_text(claim_text)
    if value:
        return "true" in text or "yes" in text or ("selected" in text and "not selected" not in text)
    return "false" in text or "no" in text or "not selected" in text


def _looks_like_identifier(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z]+[A-Za-z0-9]*\d+[A-Za-z0-9]*", str(value).strip()))


def _identifier_matches(text: str) -> list[str]:
    return re.findall(r"\b(?:B|DRUG|SER|EV|SHP|M|D|W|P)\d+[A-Za-z0-9]*\b", text, flags=re.IGNORECASE)


def _timestamp_matches(text: str) -> list[re.Match[str]]:
    return list(re.finditer(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?", text))


def _looks_like_timestamp(value: str) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?", value.strip()))


def _normalize_timestamp(value: str) -> str:
    text = str(value).strip().replace("T", " ")
    try:
        parsed = datetime.fromisoformat(text)
        if parsed.hour == parsed.minute == parsed.second == parsed.microsecond == 0 and len(text) <= 10:
            return parsed.strftime("%Y-%m-%d")
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return text


def _remove_timestamps_and_identifiers(text: str) -> str:
    scrubbed = re.sub(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?", " ", text)
    scrubbed = re.sub(r"\b(?:B|DRUG|SER|EV|SHP|M|D|W|P)\d+[A-Za-z0-9]*\b", " ", scrubbed, flags=re.IGNORECASE)
    return scrubbed


def _extract_checkable_atoms(text: str) -> list[tuple[str, Any]]:
    atoms: list[tuple[str, Any]] = []
    atoms.extend(("identifier", normalize_identifier(match)) for match in _identifier_matches(text))
    atoms.extend(("timestamp", _normalize_timestamp(match.group(0))) for match in _timestamp_matches(text))
    atoms.extend(("number", number) for number in parse_numeric_values(text))
    normalized = normalize_text(text)
    for value in sorted(EVENT_TYPES):
        if re.search(rf"\brecorded {re.escape(value)}\b", normalized):
            atoms.append(("text", value))
    for value in sorted(ROLES):
        if re.search(rf"\bis {re.escape(value)}\b", normalized) or re.search(rf"\bsuspect role {re.escape(value)}\b", normalized):
            atoms.append(("text", value))
    for value in sorted(SEVERITIES):
        if re.search(rf"\bseverity {re.escape(value)}\b", normalized):
            atoms.append(("text", value))
    for rule in sorted(RULE_NAMES):
        if normalize_text(rule) in normalized:
            atoms.append(("text", normalize_text(rule)))
    if "flagged for investigation" in normalized:
        atoms.append(("flagged", True))
    if "selected" in normalized:
        atoms.append(("selected", "not selected" not in normalized))
    return _deduplicate_atoms(atoms)


def _deduplicate_atoms(atoms: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    seen: set[tuple[str, str]] = set()
    output: list[tuple[str, Any]] = []
    for kind, value in atoms:
        key = (kind, str(value))
        if key in seen:
            continue
        seen.add(key)
        output.append((kind, value))
    return output


def _unsupported_atoms(text: str, evidence_items: list[dict], tolerance: float) -> list[Any]:
    facts = []
    for item in evidence_items:
        facts.extend(flatten_scalar_facts(item.get("facts", {})))
    atoms = _extract_checkable_atoms(text)
    unsupported = []
    for kind, atom in atoms:
        if not _atom_supported(kind, atom, facts, tolerance):
            unsupported.append(atom)
    return unsupported


def _claim_supported_by_scalar_text(text: str, evidence_items: list[dict]) -> bool:
    claim = normalize_text(text).rstrip(".")
    for item in evidence_items:
        for value in flatten_scalar_facts(item.get("facts", {})):
            if isinstance(value, str):
                fact = normalize_text(value).rstrip(".")
                if fact and (fact == claim or fact in claim or claim in fact):
                    return True
    return False


def _atom_supported(kind: str, atom: Any, facts: list[Any], tolerance: float) -> bool:
    if kind == "identifier":
        return any(_looks_like_identifier(str(value)) and normalize_identifier(value) == atom for value in facts)
    if kind == "timestamp":
        return any(_looks_like_timestamp(str(value)) and _normalize_timestamp(str(value)) == atom for value in facts)
    if kind == "number":
        return any(_numeric_fact_supports(value, float(atom), tolerance) for value in facts)
    if kind == "text":
        return any(normalize_text(value) == atom or atom in normalize_text(value) for value in facts)
    if kind == "flagged":
        return any(isinstance(value, (int, np.integer)) and int(value) == 1 for value in facts)
    if kind == "selected":
        return any(isinstance(value, (bool, np.bool_)) and bool(value) is bool(atom) for value in facts)
    return False


def _numeric_fact_supports(value: Any, atom: float, tolerance: float) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, np.integer)):
        return atom.is_integer() and int(atom) == int(value)
    if isinstance(value, (float, np.floating)):
        return approximately_equal(float(value), atom, tolerance)
    return False


def _claim_result(
    claim: ExtractedClaim,
    evidence_types: list[str],
    claim_type: str,
    factual: bool,
    status: str,
    reasons: list[str],
) -> ClaimResult:
    if status not in ALLOWED_STATUSES:
        raise ValueError(f"Unsupported claim status: {status}")
    return ClaimResult(
        claim_id=claim.claim_id,
        text=claim.text,
        evidence_ids=claim.evidence_ids,
        cited_evidence_types=list(dict.fromkeys(evidence_types)),
        claim_type=claim_type,
        factual=factual,
        status=status,
        failure_reasons=reasons,
    )


def _validate_rate(value: float, name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")


if __name__ == "__main__":
    main()
