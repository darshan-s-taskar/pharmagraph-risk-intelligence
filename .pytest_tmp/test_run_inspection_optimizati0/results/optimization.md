# PharmaGraph-Integrity Inspection Optimization

## Protocol

- Fixed test split.
- Frozen GraphSAGE and LightGBM scores.
- No model retraining.
- Budgets from 1% to 30%.
- Equal unit inspection cost.
- Labels used only for post-hoc interception measurement.

## Strategy Definitions

- GraphSAGE top-k: rank by frozen GraphSAGE probability.
- LightGBM top-k: rank by frozen LightGBM probability.
- FIFO: rank by earliest batch event timestamp.
- Expected random: analytical uniform random expectation.

## Key Budget Results

| Budget | Inspections | FIFO Interception | GraphSAGE Interception | LightGBM Interception | Random Expected | GraphSAGE Precision@k |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0000 | 1.0000 | 0.5000 | 0.0000 | 0.0000 | 0.2500 | 0.0000 |

## Curve Summary

| strategy | partial_interception_auc | normalized_interception_auc | interception_at_1_percent | interception_at_5_percent | interception_at_10_percent | interception_at_20_percent | interception_at_30_percent | budget_to_50_percent_interception | budget_to_80_percent_interception | budget_to_100_percent_interception |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GraphSAGE | 0.0625 | 0.2500 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 26% | Not reached | Not reached |
| LightGBM | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | Not reached | Not reached | Not reached |
| FIFO | 0.1250 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 1% | Not reached | Not reached |
| Random Expected | 0.0938 | 0.3750 | 0.2500 | 0.2500 | 0.2500 | 0.2500 | 0.5000 | 26% | Not reached | Not reached |

## Main Finding

FIFO achieved the strongest descriptive budget curve on this test split. Results should be reported without changing saved model scores or thresholds based on test performance.

## Limitations

- Synthetic dataset.
- Single prototype seed.
- Only 20 counterfeit test batches.
- Inspection costs are assumed equal for every batch.
- Random strategy is represented by its analytical expected performance.
- Multi-seed evaluation remains for the paper phase.