# PharmaGraph-Integrity Source Localization

## Protocol

- Candidate generation used event paths and supply topology without source labels.
- Scoring-profile selection used counterfeit validation batches only.
- The selected profile was frozen before fixed test evaluation.
- Test counterfeit count: 1.
- Candidate roles: distributor and warehouse.

## Selected Scoring Profile

`balanced` with weights: embedding_similarity=0.3, actor_risk=0.25, violation_signal=0.2, path_proximity=0.15, on_path=0.1

## Validation Results

| profile | candidate_coverage | top1_accuracy | top3_accuracy | top5_accuracy | mrr | selected |
| --- | --- | --- | --- | --- | --- | --- |
| balanced | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | True |
| relational | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.5000 | False |

## Test Results

| Method | Candidate Coverage | Top-1 | Top-3 | Top-5 | MRR |
| --- | --- | --- | --- | --- | --- |
| Proposed Localizer | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Expected Random Ranking | 1.0000 | 0.2000 | 0.6000 | 1.0000 | 0.4567 |

## Improvement Over Random

| localizer_minus_random_top1 | localizer_minus_random_top3 | localizer_minus_random_top5 | localizer_minus_random_mrr |
| --- | --- | --- | --- |
| 0.8000 | 0.4000 | 0.0000 | 0.5433 |

## Example Ranked Investigation

Batch ID: `B2`

| rank | candidate_node_id | candidate_role | final_score | is_true_source |
| --- | --- | --- | --- | --- |
| 1 | D2 | distributor | 0.8750 | True |
| 2 | D3 | distributor | 0.5061 | False |
| 3 | W1 | warehouse | 0.4998 | False |
| 4 | W2 | warehouse | 0.4205 | False |
| 5 | D1 | distributor | 0.1500 | False |

True source rank: 1

## Limitations

- Synthetic dataset.
- Single prototype seed.
- Only 20 counterfeit test batches.
- Source-localization scoring is heuristic fusion over learned and operational evidence.
- Bayesian source baseline is deferred to the paper phase.

The method ranks plausible source candidates. It does not prove which node committed fraud.
