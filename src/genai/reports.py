"""Evidence-grounded pharmaceutical investigation report generation."""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config
from src.genai.llm import GroundedLLMClient


REQUIRED_HEADINGS = [
    "# Pharmaceutical Supply Chain Investigation Report",
    "## Batch Reference",
    "## Summary",
    "## Timeline",
    "## Findings",
    "## Probable Source",
    "## Recommended Action",
    "## Consumer Summary",
]
ALLOWED_SOURCES = {
    "data/batches.csv",
    "data/events.csv",
    "data/violations.csv",
    "data/batch_risk_scores.csv",
    "data/source_suspects.csv",
    "data/inspection_plan.csv",
    "data/nodes.csv",
}
BANNED_FIELDS = {
    "batch_authenticity",
    "true_source_node_id",
    "attack_types",
    "inspection_priority",
    "is_counterfeit",
    "node_risk_label",
    "edge_risk_label",
}
BANNED_SOURCES = {
    "data/labels_batches.csv",
    "data/labels_nodes.csv",
    "data/labels_edges.csv",
    "data/attack_manifest.csv",
}
BANNED_CERTAINTY_PHRASES = {
    "confirmed counterfeit",
    "definitely counterfeit",
    "committed fraud",
    "proven guilty",
    "definitely fraud",
    "model proved the source",
}


def load_report_inputs(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Load operational report inputs without reading label or attack files."""
    data_dir = Path(config["paths"]["data_dir"])
    paths = {
        "batches": data_dir / "batches.csv",
        "events": data_dir / "events.csv",
        "violations": data_dir / "violations.csv",
        "batch_risk_scores": data_dir / "batch_risk_scores.csv",
        "source_suspects": data_dir / "source_suspects.csv",
        "inspection_plan": data_dir / "inspection_plan.csv",
        "nodes": data_dir / "nodes.csv",
    }
    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required report input not found ({name}): {path}")
    return {name: pd.read_csv(path) for name, path in paths.items()}


def select_report_batches(
    risk_scores_df: pd.DataFrame,
    config: dict[str, Any],
    count: int | None = None,
) -> list[str]:
    """Select top-risk flagged batches deterministically."""
    requested = int(count if count is not None else config["genai"]["reports"]["report_count"])
    required = {"batch_id", "gnn_risk_score", "gnn_prediction"}
    missing = required.difference(risk_scores_df.columns)
    if missing:
        raise ValueError(f"batch_risk_scores missing columns: {sorted(missing)}")
    flagged = risk_scores_df.loc[risk_scores_df["gnn_prediction"].astype(int) == 1].copy()
    flagged["gnn_risk_score"] = pd.to_numeric(flagged["gnn_risk_score"], errors="coerce")
    flagged = flagged.sort_values(["gnn_risk_score", "batch_id"], ascending=[False, True])
    return flagged["batch_id"].head(requested).astype(str).tolist()


def build_evidence_pack(batch_id: str, inputs: dict[str, pd.DataFrame], config: dict[str, Any]) -> dict:
    """Build a deterministic operational evidence pack for one batch."""
    if not str(batch_id).strip():
        raise ValueError("batch_id must be non-empty.")
    builder = _EvidenceBuilder(config["project"]["name"], str(batch_id))
    _add_batch_metadata(builder, batch_id, inputs["batches"])
    _add_risk_assessment(builder, batch_id, inputs["batch_risk_scores"])
    _add_inspection_plan(builder, batch_id, inputs["inspection_plan"])
    _add_timeline(builder, batch_id, inputs["events"], config)
    _add_violations(builder, batch_id, inputs["violations"])
    _add_suspects(builder, batch_id, inputs["source_suspects"], config)
    evidence_pack = builder.to_pack()
    validate_evidence_pack(evidence_pack)
    return evidence_pack


def validate_evidence_pack(evidence_pack: dict) -> None:
    """Validate evidence-pack structure and absence of ground-truth fields."""
    batch_id = evidence_pack.get("batch_id")
    if not isinstance(batch_id, str) or not batch_id.strip():
        raise ValueError("Evidence pack batch_id must be non-empty.")
    items = evidence_pack.get("evidence_items")
    if not isinstance(items, list) or not items:
        raise ValueError("Evidence pack must contain evidence_items.")
    ids = [item.get("evidence_id") for item in items]
    expected = [f"E{i}" for i in range(1, len(items) + 1)]
    if len(ids) != len(set(ids)):
        raise ValueError("Evidence IDs must be unique.")
    if ids != expected:
        raise ValueError("Evidence IDs must be sequential E1 through En.")
    _reject_banned_fields(evidence_pack)
    _reject_non_finite_values(evidence_pack)
    for item in items:
        source = item.get("source")
        if source not in ALLOWED_SOURCES:
            raise ValueError(f"Evidence source is not allowed: {source}")
        if source in BANNED_SOURCES or "labels_" in str(source) or "attack_manifest" in str(source):
            raise ValueError(f"Ground-truth source is not allowed: {source}")
    _validate_timeline_order(items)
    _validate_timeline_summary(items)
    _validate_violation_summary(items)
    _validate_risk_scores(items)
    _validate_suspect_ranks(items)


def get_evidence_id_by_type(evidence_pack: dict, evidence_type: str) -> str:
    """Return the single evidence ID for a required evidence type."""
    matches = [
        item["evidence_id"]
        for item in evidence_pack.get("evidence_items", [])
        if item.get("evidence_type") == evidence_type
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one evidence item of type {evidence_type!r}; found {len(matches)}."
        )
    return matches[0]


def render_template_report(evidence_pack: dict) -> str:
    """Render a deterministic Markdown investigation report from evidence."""
    validate_evidence_pack(evidence_pack)
    by_type = _items_by_type(evidence_pack)
    metadata = by_type["batch_metadata"][0]
    risk = by_type["risk_assessment"][0]
    inspection = by_type["inspection_plan"][0]
    timeline_summary = by_type["timeline_summary"][0]
    violation_summary = by_type["violation_summary"][0]
    timeline = by_type.get("timeline_event", [])
    violations = by_type.get("custody_violation", [])
    no_violation_notes = by_type.get("custody_violation_summary", [])
    suspects = by_type.get("ranked_suspect", []) + by_type.get("suspect_summary", [])
    meta_facts = metadata["facts"]
    risk_facts = risk["facts"]
    inspection_facts = inspection["facts"]
    batch_id = evidence_pack["batch_id"]
    risk_score = _format_float(risk_facts["gnn_risk_score"])
    flagged_text = "flagged for investigation" if int(risk_facts["gnn_prediction"]) == 1 else "not flagged by the GNN threshold"
    timeline_summary_id = get_evidence_id_by_type(evidence_pack, "timeline_summary")
    violation_summary_id = get_evidence_id_by_type(evidence_pack, "violation_summary")
    timeline_count = int(timeline_summary["facts"]["event_count"])
    violation_count = int(violation_summary["facts"]["violation_count"])
    lines = [
        "# Pharmaceutical Supply Chain Investigation Report",
        "",
        "## Batch Reference",
        "",
        (
            f"Batch {batch_id} is recorded as drug {meta_facts.get('drug_id', 'unknown')} "
            f"with quantity {meta_facts.get('quantity', 'unknown')} and declared manufacturer "
            f"{meta_facts.get('declared_manufacturer', 'unknown')}. [{metadata['evidence_id']}]"
        ),
        "",
        "## Summary",
        "",
        (
            f"The batch received an integrity-risk score of {risk_score} and was "
            f"{flagged_text}. [{risk['evidence_id']}]"
        ),
        (
            f"The inspection plan rank is {inspection_facts.get('inspection_rank', 'not available')} "
            f"and selected_under_default_budget is "
            f"{inspection_facts.get('selected_under_default_budget', 'not available')}. "
            f"[{inspection['evidence_id']}]"
        ),
        "",
        "## Timeline",
        "",
    ]
    for item in timeline:
        facts = item["facts"]
        lines.append(
            "- "
            f"Event {facts.get('event_id', 'unknown')} recorded {facts.get('event_type', 'unknown')} "
            f"at {facts.get('timestamp', 'unknown')} at node {facts.get('node_id', 'unknown')}. "
            f"[{item['evidence_id']}]"
        )
    if not timeline:
        lines.append(f"- No custody events were available for this batch. [{timeline_summary_id}]")
    lines.extend(["", "## Findings", ""])
    lines.append(f"The evidence pack records {timeline_count} timeline events for this batch. [{timeline_summary_id}]")
    lines.append(f"The evidence pack records {violation_count} custody-rule violations for this batch. [{violation_summary_id}]")
    for item in violations:
        facts = item["facts"]
        lines.append(
            "- "
            f"Custody rule {facts.get('rule_name', 'unknown')} recorded severity "
            f"{facts.get('severity', 'unknown')} at node {facts.get('node_id', 'unknown')}. "
            f"[{item['evidence_id']}]"
        )
    for item in no_violation_notes:
        lines.append(f"- {item['facts']['statement']}. [{item['evidence_id']}]")
    lines.extend(["", "## Probable Source", ""])
    ranked_suspects = [item for item in suspects if item["evidence_type"] == "ranked_suspect"][:5]
    if ranked_suspects:
        for item in ranked_suspects:
            facts = item["facts"]
            lines.append(
                "- "
                f"Ranked source candidate {facts.get('rank')} is {facts.get('suspect_role')} "
                f"{facts.get('suspect_node_id')} with suspect score "
                f"{_format_float(facts.get('suspect_score'))}; this ranking is an investigative "
                f"lead rather than proof of misconduct. [{item['evidence_id']}]"
            )
    else:
        item = suspects[0]
        lines.append(f"- {item['facts']['statement']}. [{item['evidence_id']}]")
    first_timeline_id = timeline[0]["evidence_id"] if timeline else timeline_summary_id
    lines.extend(
        [
            "",
            "## Recommended Action",
            "",
            (
                "Recommended action: inspect the physical batch and audit the associated "
                f"custody records before release. [{risk['evidence_id']}][{first_timeline_id}]"
            ),
            (
                "Recommended action: review ranked source candidates as investigative leads "
                f"that require verification, not as determinations of guilt. "
                f"[{suspects[0]['evidence_id']}]"
            ),
            "",
            "## Consumer Summary",
            "",
            (
                f"Batch {batch_id} was {flagged_text} with integrity-risk score "
                f"{risk_score}. [{risk['evidence_id']}]"
            ),
            (
                f"The custody timeline contains {timeline_count} recorded events and "
                f"{violation_count} recorded custody-rule violations. [{timeline_summary_id}][{violation_summary_id}]"
            ),
            (
                "The proposed next step is verification through inspection and custody-record "
                f"audit before release. [{risk['evidence_id']}][{inspection['evidence_id']}]"
            ),
        ]
    )
    return "\n".join(lines).strip() + "\n"


def build_system_prompt() -> str:
    """Build the regulator report-writing system prompt."""
    return (
        "You are writing a pharmaceutical supply-chain regulator investigation report.\n\n"
        "Rules:\n"
        "1. Use only facts present in the supplied evidence pack.\n"
        "2. Do not use external knowledge.\n"
        "3. Do not invent a node, event, date, measurement, score, or violation.\n"
        "4. Do not describe the batch as confirmed counterfeit.\n"
        "5. Do not describe any suspect as guilty.\n"
        "6. After every factual sentence, cite one or more evidence IDs such as [E3].\n"
        "7. Use only evidence IDs that exist.\n"
        "8. Repeat numerical values exactly as supplied.\n"
        "9. Use the required headings.\n"
        "10. Write exactly three sentences in Consumer Summary."
    )


def build_user_prompt(evidence_pack: dict) -> str:
    """Build the evidence-pack user prompt as formatted JSON."""
    return "Evidence pack:\n" + json.dumps(_json_safe(evidence_pack), indent=2, sort_keys=True)


def validate_report_structure(report_text: str, valid_evidence_ids: set[str]) -> tuple[bool, list[str]]:
    """Run a basic structural citation guard for generated reports."""
    errors: list[str] = []
    for heading in REQUIRED_HEADINGS:
        if heading not in report_text:
            errors.append(f"Missing required heading: {heading}")
    citations = set(re.findall(r"\[(E\d+)\]", report_text))
    if not citations:
        errors.append("Report contains no evidence citations.")
    unknown = citations.difference(valid_evidence_ids)
    if unknown:
        errors.append(f"Report uses unknown evidence IDs: {sorted(unknown)}")
    for line in report_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not re.search(r"\[E\d+\]", stripped):
            errors.append(f"Line lacks evidence citation: {stripped[:80]}")
    consumer_lines = _consumer_summary_lines(report_text)
    if len(consumer_lines) != 3:
        errors.append("Consumer Summary must contain exactly three non-empty sentences or lines.")
    lower_report = report_text.lower()
    for phrase in BANNED_CERTAINTY_PHRASES:
        if phrase in lower_report:
            errors.append(f"Report contains banned certainty phrase: {phrase}")
    return not errors, errors


def generate_report_for_batch(
    batch_id: str,
    config: dict,
    inputs: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Generate and save a grounded report for one batch."""
    report_inputs = inputs if inputs is not None else load_report_inputs(config)
    evidence_pack = build_evidence_pack(batch_id, report_inputs, config)
    template_report = render_template_report(evidence_pack)
    client = GroundedLLMClient(config)
    llm_response = client.generate(
        build_system_prompt(),
        build_user_prompt(evidence_pack),
        template_report,
    )
    valid_ids = {item["evidence_id"] for item in evidence_pack["evidence_items"]}
    ok, _errors = validate_report_structure(llm_response.text, valid_ids)
    structural_fallback_used = False
    report_text = llm_response.text
    if not ok:
        report_text = template_report
        structural_fallback_used = True
    consumer_summary = extract_consumer_summary(report_text)
    paths = _report_paths(batch_id, config)
    paths["output_dir"].mkdir(parents=True, exist_ok=True)
    paths["evidence_path"].write_text(
        json.dumps(_json_safe(evidence_pack), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    paths["report_path"].write_text(report_text, encoding="utf-8")
    paths["consumer_summary_path"].write_text(consumer_summary, encoding="utf-8")
    return {
        "batch_id": batch_id,
        "report_text": report_text,
        "consumer_summary": consumer_summary,
        "evidence_pack": evidence_pack,
        "requested_mode": llm_response.requested_mode,
        "used_mode": "template" if structural_fallback_used else llm_response.used_mode,
        "llm_fallback_used": bool(llm_response.fallback_used),
        "structural_fallback_used": structural_fallback_used,
        "report_path": str(paths["report_path"]),
        "evidence_path": str(paths["evidence_path"]),
        "consumer_summary_path": str(paths["consumer_summary_path"]),
    }


def run_report_generation(
    config: dict[str, Any],
    batch_id: str | None = None,
    count: int | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Generate selected grounded reports and write manifest/summary outputs."""
    run_config = copy.deepcopy(config)
    if mode is not None:
        run_config["genai"]["mode"] = mode
    if batch_id is not None:
        run_config["genai"]["reports"]["report_count"] = 1
    elif count is not None:
        run_config["genai"]["reports"]["report_count"] = int(count)
    inputs = load_report_inputs(run_config)
    batch_ids = [batch_id] if batch_id else select_report_batches(
        inputs["batch_risk_scores"],
        run_config,
        count=count,
    )
    reports: list[dict[str, Any]] = []
    for selected_id in batch_ids:
        reports.append(generate_report_for_batch(selected_id, run_config, inputs))
    manifest = _build_manifest(reports, inputs["batch_risk_scores"])
    reports_config = run_config["genai"]["reports"]
    manifest_path = Path(reports_config["manifest_csv"])
    summary_path = Path(reports_config["summary_json"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    summary = _build_generation_summary(run_config, reports)
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    return {
        "selected_batch_ids": batch_ids,
        "reports": reports,
        "manifest": manifest,
        "summary": summary,
        "manifest_path": str(manifest_path),
        "summary_path": str(summary_path),
    }


def extract_consumer_summary(report_text: str) -> str:
    """Extract the Consumer Summary section text."""
    return "\n".join(_consumer_summary_lines(report_text)).strip() + "\n"


def main() -> None:
    """CLI for Day 13 grounded report generation."""
    parser = argparse.ArgumentParser(description="Generate grounded investigation reports.")
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--mode", choices=["template", "openai_compatible", "ollama"], default=None)
    args = parser.parse_args()
    config = load_config()
    result = run_report_generation(config, batch_id=args.batch_id, count=args.count, mode=args.mode)
    summary = result["summary"]
    manifest = result["manifest"]
    print("Grounded report generation complete.")
    print(f"Requested mode: {summary['requested_mode']}")
    print(f"Selected batch IDs: {result['selected_batch_ids']}")
    print(f"Report count: {summary['report_count']}")
    print(f"Used modes: {manifest[['batch_id', 'used_mode']].to_dict('records')}")
    print(f"Evidence item counts: {manifest[['batch_id', 'evidence_item_count']].to_dict('records')}")
    print(f"Citation counts: {manifest[['batch_id', 'citation_count']].to_dict('records')}")
    print(f"LLM fallback count: {summary['llm_fallback_count']}")
    print(f"Structural fallback count: {summary['structural_fallback_count']}")
    print(f"Output paths: manifest={result['manifest_path']}, summary={result['summary_path']}")
    print("Ground-truth files read: False")
    print("attack_manifest.csv read: False")
    print("Day 14 consistency evaluation pending: True")
    if result["reports"]:
        print("\nExample report:\n")
        print(result["reports"][0]["report_text"])


class _EvidenceBuilder:
    """Deterministic evidence-item builder."""

    def __init__(self, project: str, batch_id: str) -> None:
        self.project = project
        self.batch_id = batch_id
        self.items: list[dict[str, Any]] = []

    def add(self, evidence_type: str, facts: dict[str, Any], source: str) -> None:
        evidence_id = f"E{len(self.items) + 1}"
        self.items.append(
            {
                "evidence_id": evidence_id,
                "evidence_type": evidence_type,
                "facts": _compact_facts(facts),
                "source": source,
            }
        )

    def to_pack(self) -> dict[str, Any]:
        return {
            "project": self.project,
            "batch_id": self.batch_id,
            "purpose": "operational_integrity_investigation",
            "evidence_items": self.items,
            "quality_checks": {
                "ground_truth_files_read": False,
                "evidence_ids_unique": True,
                "timeline_sorted": True,
            },
        }


def _add_batch_metadata(builder: _EvidenceBuilder, batch_id: str, batches_df: pd.DataFrame) -> None:
    rows = batches_df.loc[batches_df["batch_id"].astype(str) == str(batch_id)]
    if rows.empty:
        raise ValueError(f"Batch metadata not found for {batch_id}.")
    allowed = [
        "batch_id",
        "drug_id",
        "drug_name",
        "quantity",
        "manufacturing_date",
        "expiry_date",
        "serialization_id",
        "declared_manufacturer",
    ]
    builder.add("batch_metadata", _row_facts(rows.iloc[0], allowed), "data/batches.csv")


def _add_risk_assessment(builder: _EvidenceBuilder, batch_id: str, risk_df: pd.DataFrame) -> None:
    rows = risk_df.loc[risk_df["batch_id"].astype(str) == str(batch_id)]
    if rows.empty:
        raise ValueError(f"Risk score not found for {batch_id}.")
    facts = _row_facts(rows.iloc[0], ["batch_id", "gnn_risk_score", "gnn_prediction", "split"])
    if int(facts["gnn_prediction"]) == 1:
        facts["interpretation"] = "flagged for investigation"
    else:
        facts["interpretation"] = "not flagged by the GNN threshold"
    builder.add("risk_assessment", facts, "data/batch_risk_scores.csv")


def _add_inspection_plan(builder: _EvidenceBuilder, batch_id: str, plan_df: pd.DataFrame) -> None:
    rows = plan_df.loc[plan_df["batch_id"].astype(str) == str(batch_id)]
    if rows.empty:
        facts = {
            "batch_id": batch_id,
            "inspection_rank": "not available",
            "selected_under_default_budget": "not available",
        }
    else:
        facts = _row_facts(rows.iloc[0], ["batch_id", "inspection_rank", "selected_under_default_budget"])
    builder.add("inspection_plan", facts, "data/inspection_plan.csv")


def _add_timeline(
    builder: _EvidenceBuilder,
    batch_id: str,
    events_df: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    max_events = int(config["genai"]["reports"]["max_timeline_events"])
    rows = events_df.loc[events_df["batch_id"].astype(str) == str(batch_id)].copy()
    if rows.empty:
        rows = rows.copy()
        sorted_rows = rows
    else:
        rows["timestamp_sort"] = pd.to_datetime(rows["timestamp"], errors="coerce")
        sorted_rows = rows.sort_values(["timestamp_sort", "event_id"], na_position="last").head(max_events)
    timestamps = list(sorted_rows["timestamp"]) if not sorted_rows.empty else []
    builder.add(
        "timeline_summary",
        {
            "event_count": int(len(sorted_rows)),
            "first_event_timestamp": timestamps[0] if timestamps else None,
            "last_event_timestamp": timestamps[-1] if timestamps else None,
        },
        "data/events.csv",
    )
    fields = [
        "event_id",
        "event_type",
        "timestamp",
        "node_id",
        "related_node_id",
        "shipment_id",
        "scan_count",
        "temperature_c",
    ]
    for _, row in sorted_rows.iterrows():
        builder.add("timeline_event", _row_facts(row, fields), "data/events.csv")


def _add_violations(builder: _EvidenceBuilder, batch_id: str, violations_df: pd.DataFrame) -> None:
    rows = violations_df.loc[violations_df["batch_id"].astype(str) == str(batch_id)].copy()
    rows = rows.sort_values(["rule_name", "severity", "node_id", "event_id", "related_event_id"], na_position="last")
    builder.add(
        "violation_summary",
        {
            "violation_count": int(len(rows)),
            "counts_by_rule": _sorted_value_counts(rows, "rule_name"),
            "counts_by_severity": _sorted_value_counts(rows, "severity"),
        },
        "data/violations.csv",
    )
    if rows.empty:
        builder.add(
            "custody_violation_summary",
            {
                "batch_id": batch_id,
                "statement": "no custody-rule violations were recorded for this batch",
            },
            "data/violations.csv",
        )
        return
    fields = ["rule_name", "severity", "node_id", "event_id", "related_event_id"]
    for _, row in rows.iterrows():
        builder.add("custody_violation", _row_facts(row, fields), "data/violations.csv")


def _add_suspects(
    builder: _EvidenceBuilder,
    batch_id: str,
    suspects_df: pd.DataFrame,
    config: dict[str, Any],
) -> None:
    max_suspects = int(config["genai"]["reports"]["max_suspects"])
    rows = suspects_df.loc[suspects_df["batch_id"].astype(str) == str(batch_id)].copy()
    if rows.empty:
        builder.add(
            "suspect_summary",
            {"batch_id": batch_id, "statement": "no ranked source candidate was available"},
            "data/source_suspects.csv",
        )
        return
    rows["rank"] = pd.to_numeric(rows["rank"], errors="coerce")
    rows = rows.sort_values(["rank", "suspect_node_id"], ascending=[True, True]).head(max_suspects)
    fields = [
        "rank",
        "suspect_node_id",
        "suspect_role",
        "suspect_score",
        "on_path",
        "embedding_similarity",
        "actor_risk",
        "violation_signal",
        "path_proximity",
        "evidence_summary",
    ]
    for _, row in rows.iterrows():
        builder.add("ranked_suspect", _row_facts(row, fields), "data/source_suspects.csv")


def _row_facts(row: pd.Series, fields: list[str]) -> dict[str, Any]:
    return {field: _clean_scalar(row[field]) for field in fields if field in row.index and not _is_missing(row[field])}


def _compact_facts(facts: dict[str, Any]) -> dict[str, Any]:
    return {
        key: _clean_scalar(value)
        for key, value in facts.items()
        if value is None or not _is_missing(value)
    }


def _sorted_value_counts(dataframe: pd.DataFrame, column: str) -> dict[str, int]:
    if dataframe.empty or column not in dataframe.columns:
        return {}
    values = dataframe[column].dropna().astype(str)
    counts = values.value_counts().sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def _clean_scalar(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _reject_banned_fields(value: Any) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key) in BANNED_FIELDS:
                raise ValueError(f"Banned ground-truth field found in evidence pack: {key}")
            _reject_banned_fields(child)
    elif isinstance(value, list):
        for child in value:
            _reject_banned_fields(child)


def _reject_non_finite_values(value: Any) -> None:
    if isinstance(value, dict):
        for child in value.values():
            _reject_non_finite_values(child)
    elif isinstance(value, list):
        for child in value:
            _reject_non_finite_values(child)
    elif isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            raise ValueError("Evidence pack contains NaN or Infinity.")


def _validate_timeline_order(items: list[dict[str, Any]]) -> None:
    timestamps = [
        pd.to_datetime(item["facts"].get("timestamp"), errors="coerce")
        for item in items
        if item.get("evidence_type") == "timeline_event"
    ]
    if any(pd.isna(ts) for ts in timestamps):
        raise ValueError("Timeline evidence contains an unparseable timestamp.")
    if timestamps != sorted(timestamps):
        raise ValueError("Timeline timestamps must be ordered.")


def _validate_timeline_summary(items: list[dict[str, Any]]) -> None:
    summaries = [item for item in items if item.get("evidence_type") == "timeline_summary"]
    if len(summaries) != 1:
        raise ValueError("Evidence pack must contain exactly one timeline_summary.")
    timeline = [item for item in items if item.get("evidence_type") == "timeline_event"]
    facts = summaries[0]["facts"]
    event_count = _require_non_negative_int(facts.get("event_count"), "timeline_summary.event_count")
    if event_count != len(timeline):
        raise ValueError("timeline_summary.event_count must equal the number of timeline_event items.")
    if not timeline:
        if facts.get("first_event_timestamp") is not None or facts.get("last_event_timestamp") is not None:
            raise ValueError("Empty timeline summary timestamps must be null.")
        return
    timestamps = [item["facts"]["timestamp"] for item in timeline]
    if facts.get("first_event_timestamp") != timestamps[0]:
        raise ValueError("timeline_summary.first_event_timestamp does not match the sorted timeline.")
    if facts.get("last_event_timestamp") != timestamps[-1]:
        raise ValueError("timeline_summary.last_event_timestamp does not match the sorted timeline.")


def _validate_violation_summary(items: list[dict[str, Any]]) -> None:
    summaries = [item for item in items if item.get("evidence_type") == "violation_summary"]
    if len(summaries) != 1:
        raise ValueError("Evidence pack must contain exactly one violation_summary.")
    violations = [item for item in items if item.get("evidence_type") == "custody_violation"]
    facts = summaries[0]["facts"]
    violation_count = _require_non_negative_int(facts.get("violation_count"), "violation_summary.violation_count")
    if violation_count != len(violations):
        raise ValueError("violation_summary.violation_count must equal individual custody_violation items.")
    counts_by_rule = facts.get("counts_by_rule", {})
    counts_by_severity = facts.get("counts_by_severity", {})
    if not isinstance(counts_by_rule, dict) or not isinstance(counts_by_severity, dict):
        raise ValueError("Violation summary counts must be mappings.")
    rule_total = sum(_require_non_negative_int(value, "counts_by_rule value") for value in counts_by_rule.values())
    severity_total = sum(
        _require_non_negative_int(value, "counts_by_severity value")
        for value in counts_by_severity.values()
    )
    if rule_total != violation_count:
        raise ValueError("counts_by_rule must sum to violation_count.")
    if severity_total != violation_count:
        raise ValueError("counts_by_severity must sum to violation_count.")


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative integer.")
    if not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field_name} must be a non-negative integer.")
    integer = int(value)
    if integer < 0:
        raise ValueError(f"{field_name} must be non-negative.")
    return integer


def _validate_risk_scores(items: list[dict[str, Any]]) -> None:
    risks = [item for item in items if item.get("evidence_type") == "risk_assessment"]
    if len(risks) != 1:
        raise ValueError("Evidence pack must contain exactly one risk assessment.")
    score = float(risks[0]["facts"]["gnn_risk_score"])
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("Risk score must be finite and between 0 and 1.")


def _validate_suspect_ranks(items: list[dict[str, Any]]) -> None:
    ranks = [
        int(item["facts"]["rank"])
        for item in items
        if item.get("evidence_type") == "ranked_suspect"
    ]
    if len(ranks) != len(set(ranks)):
        raise ValueError("Suspect ranks must be unique.")
    if ranks != sorted(ranks):
        raise ValueError("Suspect ranks must be increasing.")


def _items_by_type(evidence_pack: dict) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in evidence_pack["evidence_items"]:
        grouped.setdefault(item["evidence_type"], []).append(item)
    return grouped


def _consumer_summary_lines(report_text: str) -> list[str]:
    section = _section_text(report_text, "## Consumer Summary")
    lines = [line.strip() for line in section.splitlines() if line.strip() and not line.strip().startswith("#")]
    if len(lines) == 1:
        sentences = [
            part.strip()
            for part in re.findall(r"[^.!?]+[.!?](?:\s*(?:\[E\d+\])+)?", lines[0])
            if part.strip()
        ]
        return sentences
    return lines


def _section_text(report_text: str, heading: str) -> str:
    if heading not in report_text:
        return ""
    after = report_text.split(heading, 1)[1]
    match = re.search(r"\n##\s+", after)
    if match:
        return after[: match.start()]
    return after


def _format_float(value: Any) -> str:
    return f"{float(value):.4f}"


def _report_paths(batch_id: str, config: dict[str, Any]) -> dict[str, Path]:
    output_dir = Path(config["genai"]["reports"]["output_dir"])
    return {
        "output_dir": output_dir,
        "evidence_path": output_dir / f"{batch_id}_evidence.json",
        "report_path": output_dir / f"{batch_id}_investigation.md",
        "consumer_summary_path": output_dir / f"{batch_id}_consumer.txt",
    }


def _build_manifest(reports: list[dict[str, Any]], risk_scores_df: pd.DataFrame) -> pd.DataFrame:
    risk_lookup = risk_scores_df.set_index("batch_id")["gnn_risk_score"].to_dict()
    rows: list[dict[str, Any]] = []
    for report in reports:
        text = report["report_text"]
        rows.append(
            {
                "batch_id": report["batch_id"],
                "gnn_risk_score": float(risk_lookup[report["batch_id"]]),
                "requested_mode": report["requested_mode"],
                "used_mode": report["used_mode"],
                "llm_fallback_used": bool(report["llm_fallback_used"]),
                "structural_fallback_used": bool(report["structural_fallback_used"]),
                "evidence_item_count": len(report["evidence_pack"]["evidence_items"]),
                "citation_count": len(re.findall(r"\[E\d+\]", text)),
                "report_path": report["report_path"],
                "evidence_path": report["evidence_path"],
                "consumer_summary_path": report["consumer_summary_path"],
            }
        )
    return pd.DataFrame(rows)


def _build_generation_summary(config: dict[str, Any], reports: list[dict[str, Any]]) -> dict[str, Any]:
    all_structure_ok = True
    all_known_ids = True
    report_summaries = []
    for report in reports:
        valid_ids = {item["evidence_id"] for item in report["evidence_pack"]["evidence_items"]}
        ok, errors = validate_report_structure(report["report_text"], valid_ids)
        all_structure_ok = all_structure_ok and ok
        all_known_ids = all_known_ids and not any("unknown evidence" in error.lower() for error in errors)
        report_summaries.append(
            {
                "batch_id": report["batch_id"],
                "report_path": report["report_path"],
                "evidence_path": report["evidence_path"],
                "consumer_summary_path": report["consumer_summary_path"],
                "used_mode": report["used_mode"],
                "llm_fallback_used": report["llm_fallback_used"],
                "structural_fallback_used": report["structural_fallback_used"],
            }
        )
    return {
        "project": config["project"]["name"],
        "task": "grounded_investigation_report_generation",
        "requested_mode": config["genai"]["mode"],
        "report_count": len(reports),
        "successful_report_count": len(reports),
        "template_report_count": sum(1 for report in reports if report["used_mode"] == "template"),
        "llm_fallback_count": sum(1 for report in reports if report["llm_fallback_used"]),
        "structural_fallback_count": sum(1 for report in reports if report["structural_fallback_used"]),
        "reports": report_summaries,
        "quality_checks": {
            "ground_truth_files_read": False,
            "attack_manifest_read": False,
            "all_reports_generated": len(reports) == int(config["genai"]["reports"]["report_count"]),
            "all_reports_have_required_sections": all_structure_ok,
            "all_reports_use_known_evidence_ids": all_known_ids,
            "operational_outputs_contain_ground_truth": False,
        },
        "day14_consistency_evaluation_pending": True,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_json_safe(child) for child in value]
    if isinstance(value, tuple):
        return [_json_safe(child) for child in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        if not math.isfinite(numeric):
            return None
        return numeric
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if _is_missing(value):
        return None
    return value


if __name__ == "__main__":
    main()
