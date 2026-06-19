# PharmaGraph-Integrity Final Summary

Source: frozen local result artifacts under `results/`.

## Project and Evaluation Context

Source artifacts: `results/comparison.json`, `results/baselines.json`, `results/gnn_sage.json`.

| Field | Value |
|---|---|
| Project | PharmaGraph-Integrity |
| Task | batch authenticity |
| Evaluation split | test |
| Test batch count | 400 |
| Test positive count | 20 |
| Baseline feature count | 59 |
| Project seed | 42 |

This benchmark is synthetic and the prototype is CPU-only. The summary is not evidence of production readiness or real-world validation.

## Risk-Detection Model Comparison

Source artifact: `results/comparison_table.csv`.

| Model | Accuracy | Precision | Recall | F1 | Roc Auc | Pr Auc | Balanced Accuracy |
|---|---|---|---|---|---|---|---|
| GraphSAGE | 0.9875 | 0.8571 | 0.9000 | 0.8780 | 0.9968 | 0.9583 | 0.9461 |
| Random Forest | 0.9800 | 0.8000 | 0.8000 | 0.8000 | 0.9966 | 0.9330 | 0.8947 |
| LightGBM | 0.9775 | 0.7619 | 0.8000 | 0.7805 | 0.9946 | 0.8979 | 0.8934 |
| Rules Only | 0.9325 | 0.3871 | 0.6000 | 0.4706 | 0.7807 | 0.4180 | 0.7750 |
| Majority | 0.9500 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0500 | 0.5000 |

Source artifact: `results/comparison.json`.

| Field | Value |
|---|---|
| Best overall model | GraphSAGE |
| Strongest non-GNN baseline | Random Forest |
| GraphSAGE F1 absolute difference | 0.0780 |
| GraphSAGE recall absolute difference | 0.1000 |
| GraphSAGE PR-AUC absolute difference | 0.0254 |

## Per-Attack Comparison

Source artifact: `results/per_attack_comparison.csv`.

| Attack Type | Support | Model | Detected Count | Missed Count | Detection Rate | Support Warning |
|---|---|---|---|---|---|---|
| collusion | 11 | GraphSAGE | 11 | 0 | 1.0000 | descriptive result |
| collusion | 11 | LightGBM | 10 | 1 | 0.9091 | descriptive result |
| collusion | 11 | Random Forest | 11 | 0 | 1.0000 | descriptive result |
| collusion | 11 | Rules Only | 7 | 4 | 0.6364 | descriptive result |
| collusion | 11 | Majority | 0 | 11 | 0.0000 | descriptive result |
| collusion_any | 11 | GraphSAGE | 11 | 0 | 1.0000 | descriptive result |
| collusion_any | 11 | LightGBM | 10 | 1 | 0.9091 | descriptive result |
| collusion_any | 11 | Random Forest | 11 | 0 | 1.0000 | descriptive result |
| collusion_any | 11 | Rules Only | 7 | 4 | 0.6364 | descriptive result |
| collusion_any | 11 | Majority | 0 | 11 | 0.0000 | descriptive result |
| collusion_without_obvious_local_attack | 4 | GraphSAGE | 4 | 0 | 1.0000 | low-support warning |
| collusion_without_obvious_local_attack | 4 | LightGBM | 3 | 1 | 0.7500 | low-support warning |
| collusion_without_obvious_local_attack | 4 | Random Forest | 4 | 0 | 1.0000 | low-support warning |
| collusion_without_obvious_local_attack | 4 | Rules Only | 0 | 4 | 0.0000 | low-support warning |
| collusion_without_obvious_local_attack | 4 | Majority | 0 | 4 | 0.0000 | low-support warning |
| custody_break | 10 | GraphSAGE | 10 | 0 | 1.0000 | descriptive result |
| custody_break | 10 | LightGBM | 10 | 0 | 1.0000 | descriptive result |
| custody_break | 10 | Random Forest | 9 | 1 | 0.9000 | descriptive result |
| custody_break | 10 | Rules Only | 10 | 0 | 1.0000 | descriptive result |
| custody_break | 10 | Majority | 0 | 10 | 0.0000 | descriptive result |
| duplicate_scan | 9 | GraphSAGE | 9 | 0 | 1.0000 | descriptive result |
| duplicate_scan | 9 | LightGBM | 9 | 0 | 1.0000 | descriptive result |
| duplicate_scan | 9 | Random Forest | 8 | 1 | 0.8889 | descriptive result |
| duplicate_scan | 9 | Rules Only | 9 | 0 | 1.0000 | descriptive result |
| duplicate_scan | 9 | Majority | 0 | 9 | 0.0000 | descriptive result |
| non_collusion_counterfeit | 9 | GraphSAGE | 7 | 2 | 0.7778 | descriptive result |
| non_collusion_counterfeit | 9 | LightGBM | 6 | 3 | 0.6667 | descriptive result |
| non_collusion_counterfeit | 9 | Random Forest | 5 | 4 | 0.5556 | descriptive result |
| non_collusion_counterfeit | 9 | Rules Only | 5 | 4 | 0.5556 | descriptive result |
| non_collusion_counterfeit | 9 | Majority | 0 | 9 | 0.0000 | descriptive result |
| route_deviation | 7 | GraphSAGE | 5 | 2 | 0.7143 | descriptive result |
| route_deviation | 7 | LightGBM | 4 | 3 | 0.5714 | descriptive result |
| route_deviation | 7 | Random Forest | 5 | 2 | 0.7143 | descriptive result |
| route_deviation | 7 | Rules Only | 4 | 3 | 0.5714 | descriptive result |
| route_deviation | 7 | Majority | 0 | 7 | 0.0000 | descriptive result |

## GraphSAGE Evaluation

Source artifact: `results/gnn_sage.json`.

| Metric | Value |
|---|---|
| Protocol | transductive_full_graph |
| Selected threshold | 0.4500 |
| Hidden dimension | 64 |
| Layers | 2 |
| Dropout | 0.3000 |
| Learning rate | 0.0010 |
| Precision | 0.8571 |
| Recall | 0.9000 |
| F1 | 0.8780 |
| PR-AUC | 0.9583 |
| ROC-AUC | 0.9968 |
| Balanced accuracy | 0.9461 |

## Source-Localization Evaluation

Source artifact: `results/localization.json`.

| Metric | Value |
|---|---|
| Protocol | validation_profile_selection_then_fixed_test_evaluation |
| Selected profile | balanced |
| Evaluated batch count | 20 |
| Candidate coverage | 1.0000 |
| Top-1 accuracy | 0.6500 |
| Top-3 accuracy | 0.9500 |
| Top-5 accuracy | 1.0000 |
| MRR | 0.8042 |
| Mean candidate count | 13.1500 |
| Expected random Top-1 | 0.0761 |
| Expected random Top-3 | 0.2283 |
| Expected random Top-5 | 0.3805 |
| Expected random MRR | 0.2428 |
| Top-1 difference over random | 0.5739 |
| Top-3 difference over random | 0.7217 |
| Top-5 difference over random | 0.6195 |
| MRR difference over random | 0.5614 |

## Inspection-Budget Optimization

Source artifacts: `results/optimization.json`, `results/inspection_budget_summary.csv`.

| Metric | Value |
|---|---|
| Protocol | fixed_test_scores_posthoc_budget_evaluation |
| Evaluation split | test |
| Test batch count | 400 |
| Test positive count | 20 |
| Best strategy | GraphSAGE |
| GraphSAGE normalized AUC over random | 0.7775 |
| GraphSAGE normalized AUC over FIFO | 0.7724 |
| GraphSAGE normalized AUC over LightGBM | 0.0069 |

| Strategy | Normalized Interception Auc | Interception At 1 Percent | Interception At 5 Percent | Interception At 10 Percent | Interception At 20 Percent | Interception At 30 Percent | Budget To 50 Percent Interception | Budget To 80 Percent Interception | Budget To 100 Percent Interception |
|---|---|---|---|---|---|---|---|---|---|
| GraphSAGE | 0.9328 | 0.2000 | 0.8500 | 1.0000 | 1.0000 | 1.0000 | 3.0000 | 4.0000 | 9.0000 |
| LightGBM | 0.9259 | 0.2000 | 0.8000 | 1.0000 | 1.0000 | 1.0000 | 3.0000 | 5.0000 | 8.0000 |
| FIFO | 0.1603 | 0.0000 | 0.0500 | 0.1000 | 0.1500 | 0.3000 | Not available | Not available | Not available |
| Random Expected | 0.1553 | 0.0100 | 0.0500 | 0.1000 | 0.2000 | 0.3000 | Not available | Not available | Not available |

## GenAI Generation and Consistency Evaluation

Source artifacts: `results/genai_generation.json`, `results/genai_eval.json`.

| Metric | Value |
|---|---|
| Generation mode | template |
| Generated report count | 5 |
| LLM fallback count | 0 |
| Structural fallback count | 0 |
| Verifier | deterministic_programmatic |
| LLM judge used | false |
| Evaluated report count | 30 |
| Total factual claims | 681 |
| Verified factual claims | 681 |
| Contradicted factual claims | 0 |
| Unsupported factual claims | 0 |
| Macro factual consistency | 1.0000 |
| Micro factual consistency | 1.0000 |
| Mean citation coverage | 1.0000 |
| Controlled corruption detection rate | 1.0000 |
| Controlled corruptions excluded from primary metrics | true |

Template-mode consistency validates the grounding and checking pipeline. It is not evidence that unrestricted provider-generated LLM reports are hallucination-free.

## Available Figure Inventory

Source artifact directory: `results/figures/`.

| Figure | Size bytes |
|---|---:|
| `results/figures/genai_consistency.png` | 106030 |
| `results/figures/interception_curve.png` | 116535 |
| `results/figures/model_comparison.png` | 63401 |
| `results/figures/per_attack_detection.png` | 121633 |
| `results/figures/source_localization_topk.png` | 52168 |

## Reproducibility Information

Source artifacts: aggregate JSON files under `results/`.

| Metric | Value |
|---|---|
| Project seed | 42 |
| Train split count | 1200 |
| Validation split count | 400 |
| Test split count | 400 |
| Train positive count | 60 |
| Validation positive count | 20 |
| Test positive count | 20 |
| Comparison test-only evaluation | true |
| Comparison models retrained | false |
| Localization test used for profile selection | false |
| Optimization thresholds changed | false |
| Consistency LLM used as verifier | false |

## Limitations and Safety Interpretation

- The benchmark and all data are synthetic.
- The prototype is CPU-only and local.
- The current results represent one frozen prototype run.
- Risk scores are prioritization signals, not proof of counterfeit activity.
- Source rankings are investigative leads, not proof of misconduct or source responsibility.
- The summary does not claim publication status, patent status, production readiness, real-world validation, state-of-the-art performance, or universal superiority.

## Artifact Provenance

| Artifact | Status |
|---|---|
| `results/baselines.json` | Available |
| `results/gnn_sage.json` | Available |
| `results/comparison.json` | Available |
| `results/comparison_table.csv` | Available |
| `results/per_attack_comparison.csv` | Available |
| `results/localization.json` | Available |
| `results/optimization.json` | Available |
| `results/inspection_budget_summary.csv` | Available |
| `results/genai_generation.json` | Available |
| `results/genai_eval.json` | Available |
| `results/figures/` | Available |
