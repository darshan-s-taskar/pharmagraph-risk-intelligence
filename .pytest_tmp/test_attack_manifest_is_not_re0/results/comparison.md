# PharmaGraph-Integrity Model Comparison

## Evaluation Protocol

- Fixed 60/20/20 counterfeit split across train/validation/test.
- Test set used only for final evaluation.
- Evaluation uses 400 test batches with 20 counterfeit test batches.
- Models and thresholds were fixed before Day 10.
- No retraining occurred.
- Attack ground truth was used only for post-hoc analysis.

## Overall Test Results

| model | accuracy | precision | recall | f1 | roc_auc | pr_auc | balanced_accuracy | fp | fn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **GraphSAGE** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 | 0 |
| LightGBM | 0.6667 | 0.7500 | 0.7500 | 0.7500 | 0.8750 | 0.9500 | 0.6250 | 1 | 1 |
| Random Forest | 0.6667 | 1.0000 | 0.5000 | 0.6667 | 1.0000 | 1.0000 | 0.7500 | 0 | 2 |
| Rules Only | 0.5000 | 1.0000 | 0.2500 | 0.4000 | 0.6250 | 0.7500 | 0.6250 | 0 | 3 |
| Majority | 0.3333 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.6667 | 0.5000 | 0 | 4 |

## GraphSAGE Improvement

- Strongest non-GNN baseline: LightGBM.
- F1 absolute difference: 0.2500.
- Recall absolute difference: 0.2500.
- PR-AUC absolute difference: 0.0500.

## Per-Attack Detection

Attack-type cohorts overlap; a batch may contribute to multiple rows, so support counts should not be summed.

| Attack Type | Support | Rules Only | Random Forest | LightGBM | GraphSAGE | GNN - LightGBM | GNN - Best Baseline | Support Warning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| collusion | 3 | 0.3333 | 0.6667 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | low-support warning |
| collusion_any | 3 | 0.3333 | 0.6667 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | low-support warning |
| collusion_without_obvious_local_attack | 1 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | anecdotal only |
| custody_break | 1 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | anecdotal only |
| duplicate_scan | 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | anecdotal only |
| non_collusion_counterfeit | 1 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | anecdotal only |
| route_deviation | 1 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 | anecdotal only |

## Model Agreement

| cohort | total | both_correct | graphsage_only_correct | baseline_only_correct | both_wrong |
| --- | --- | --- | --- | --- | --- |
| all_test_batches | 6 | 4 | 2 | 0 | 0 |
| genuine_test_batches | 2 | 1 | 1 | 0 | 0 |
| counterfeit_test_batches | 4 | 3 | 1 | 0 | 0 |
| collusion_test_batches | 3 | 3 | 0 | 0 | 0 |

## Key Findings

- Best overall model: GraphSAGE.
- Strongest non-GNN baseline: LightGBM.
- GraphSAGE test F1: 1.0000.

## Limitations

- synthetic dataset.
- one random seed in prototype phase.
- only 20 counterfeit test batches.
- overlapping attack categories.
- per-attack groups may have small support.
- five-seed evaluation remains for the paper phase.

## Conclusion

GraphSAGE achieved the highest overall F1, but the collusion subgroup is too small for a strong attack-specific conclusion.
