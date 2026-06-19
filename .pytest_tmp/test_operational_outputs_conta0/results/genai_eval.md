# PharmaGraph-Integrity GenAI Consistency Evaluation

## Protocol

- Reports requested: 3
- Reports evaluated: 3
- Verifier: deterministic programmatic checker.
- LLM judge used: false.

## Aggregate Results

| report_count | total_claim_count | total_factual_claim_count | total_verified_claim_count | total_contradicted_claim_count | total_unsupported_claim_count | macro_factual_consistency_rate | micro_factual_consistency_rate | macro_hallucination_rate | micro_hallucination_rate | minimum_report_consistency | maximum_report_consistency | mean_citation_coverage_rate | reports_with_unknown_citations | reports_with_uncited_factual_claims | requested_mode_counts | used_mode_counts | llm_fallback_count | structural_fallback_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 39 | 30 | 30 | 0 | 0 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 | {"template": 3} | {"template": 3} | 0 | 0 |

## Per-Report Results

| batch_id | requested_mode | used_mode | llm_fallback_used | structural_fallback_used | total_claim_count | factual_claim_count | non_factual_claim_count | verified_claim_count | contradicted_claim_count | unsupported_claim_count | uncited_factual_claim_count | unknown_citation_count | citation_coverage_rate | factual_consistency_rate | hallucination_rate | evidence_item_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B001 | template | template | False | False | 13 | 10 | 3 | 10 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0000 | 8 |
| B002 | template | template | False | False | 13 | 10 | 3 | 10 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0000 | 8 |
| B003 | template | template | False | False | 13 | 10 | 3 | 10 | 0 | 0 | 0 | 0 | 1.0000 | 1.0000 | 0.0000 | 8 |

## Failed Real Claims

No failed factual claims were observed in the evaluated reports.

## Controlled Corruption Audit

Controlled corruptions are excluded from all primary real-report metrics.

Detection rate: 1.0000

| corruption_type | original_claim | corrupted_claim | expected_detection | actual_status | detected | failure_reason |
| --- | --- | --- | --- | --- | --- | --- |
| risk_score_corruption | The batch received an integrity-risk score of 1.0000 and was flagged for investigation. [E2] | The batch received an integrity-risk score of 0.1234 and was flagged for investigation. [E2] | contradicted | contradicted | True | Claim atom is not supported by cited evidence: 0.1234 |
| node_id_corruption | Event EV000001 recorded manufactured at 2025-01-01 00:00:00 at node M001. [E5] | Event EV000001 recorded manufactured at 2025-01-01 00:00:00 at node D999999. [E5] | contradicted | contradicted | True | Claim atom is not supported by cited evidence: D999999 |
| timestamp_corruption | Event EV000001 recorded manufactured at 2025-01-01 00:00:00 at node M001. [E5] | Event EV000001 recorded manufactured at 2099-01-01 00:00:00 at node M001. [E5] | contradicted | contradicted | True | Claim atom is not supported by cited evidence: 2099-01-01 00:00:00 |
| count_corruption | The evidence pack records 1 timeline events for this batch. [E4] | The evidence pack records 8 timeline events for this batch. [E4] | contradicted | contradicted | True | Claim atom is not supported by cited evidence: 8.0 |
| unknown_citation_corruption | Batch B001 is recorded as drug DRUG001 with quantity 100 and declared manufacturer M001. [E1] | Batch B001 is recorded as drug DRUG001 with quantity 100 and declared manufacturer M001. [E999] | unsupported | unsupported | True | Unknown evidence ID: E999 |
| uncited_claim_corruption | Batch B001 is recorded as drug DRUG001 with quantity 100 and declared manufacturer M001. [E1] | Batch B001 is recorded as drug DRUG001 with quantity 100 and declared manufacturer M001. | unsupported | unsupported | True | Factual-looking statement has no evidence citation. |

## Interpretation

The deterministic template baseline achieved complete consistency against its evidence packs. This verifies the grounding and checking pipeline but should not be interpreted as evidence that unconstrained LLM generation is hallucination-free.

## Limitations

- Template-mode reports are deterministic.
- Programmatic verification checks structured facts and citations.
- Human clarity evaluation remains for the paper phase.
- Actual provider-generated LLM reports should be evaluated separately.