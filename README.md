# PharmaGraph-Integrity

PharmaGraph-Integrity is a local, CPU-only MTech CSE research prototype for synthetic pharmaceutical supply-chain integrity analysis. It generates a synthetic supply-chain network, scores batch authenticity risk with tabular and graph models, ranks plausible source candidates for investigation, optimizes inspection budgets, and produces grounded investigation reports with deterministic factual-consistency checks.

All current data in this repository is synthetic. The system is designed for research demonstration and reproducibility, not for production regulatory use.

## Research Problem

Pharmaceutical supply chains involve many handoffs across manufacturers, distributors, warehouses, and pharmacies. Integrity failures can be difficult to detect because custody irregularities, route changes, duplicate scans, and collusive behavior may appear across multiple entities and events. This prototype studies whether graph-based batch-risk scoring, source-candidate ranking, inspection planning, and evidence-grounded reports can be combined into a transparent local research workflow.

## Prototype Contributions

- Synthetic pharmaceutical supply-chain data generation with locally configured attack injection.
- A hash-chained local SQLite event ledger and custody-rule evaluation.
- A PyTorch Geometric graph representation plus fair batch feature table and fixed train/validation/test splits.
- Batch-authenticity baselines: majority, rules-only, Random Forest, and LightGBM.
- GraphSAGE batch-risk scoring for the same batch-level task.
- Formal comparison against frozen baselines and per-attack descriptive analysis.
- Counterfeit source localization as a ranking problem over plausible distributor and warehouse candidates.
- Risk-based inspection-budget optimization using frozen model scores.
- Grounded template-mode investigation reports with cited evidence packs.
- Deterministic factual-consistency checking for generated reports.
- A local Streamlit dashboard with seven implemented custom-navigation pages.

## Responsible Novelty Statement

This project combines graph learning, operational custody evidence, source-candidate ranking, inspection-budget analysis, and grounded report checking in one synthetic pharmaceutical supply-chain prototype. The claim is limited to the implemented repository and current frozen artifacts. It is not presented as a first-ever system, a production system, or a universal improvement over all alternatives.

## Prototype Scope

In scope:

- Synthetic data generated locally from `config.yaml`.
- CPU-only training and evaluation.
- Batch-level authenticity prediction where the positive class is counterfeit.
- Validation-based model/profile/threshold selection followed by fixed test evaluation.
- Operational dashboard views that use generated local artifacts.
- Template-mode report generation that works without an external LLM service.

Out of scope:

- Real pharmaceutical-company integration.
- Production deployment.
- Clinical, regulatory, or law-enforcement decision automation.
- Real patient data.
- Real-time data streams.
- External APIs or cloud services for the core workflow.

## Non-Goals

This repository intentionally does not implement:

- real blockchain;
- IoT hardware;
- computer-vision counterfeit detection;
- digital twin simulation;
- federated learning;
- real pharmaceutical-company integration;
- cloud or production deployment.

The ledger in this project is a local hash-chained SQLite event ledger. It is not a blockchain network.

## System Architecture

```text
config.yaml
   |
   v
Synthetic topology + batch journeys + attack injection
   |
   v
Local event ledger + custody-rule violations
   |
   v
Graph construction + batch feature table + fixed splits
   |
   +--> Baseline models
   |
   +--> GraphSAGE risk model
             |
             v
      Model comparison
             |
             +--> Source localization
             |
             +--> Inspection optimization
             |
             +--> Grounded report generation
                         |
                         v
                Factual-consistency evaluation
```

## One-Command Pipeline

The root orchestrator is [run_all.py](run_all.py). It uses the current Python interpreter, runs from the repository root, preserves CPU-only execution, fails on the first mandatory-stage error, and does not launch Streamlit automatically.

Run the full implemented pipeline with:

```powershell
python run_all.py
```

Verified success indicators from `run_all.py`:

```text
Stages completed: 10 / 10
Result: SUCCESS
```

The process should exit with code `0` on success.

## Exact Stage Order Used by `run_all.py`

| # | Stage | Verified module command |
|---|---|---|
| 1 | Synthetic data generation and attack injection | `python -m src.generator.run` |
| 2 | Event ledger and custody-rule evaluation | `python -m src.ledger.run` |
| 3 | Graph, feature, and split construction | `python -m src.graph.run` |
| 4 | Baseline model training and evaluation | `python -m src.models.run_baselines` |
| 5 | GraphSAGE training and evaluation | `python -m src.models.run_gnn` |
| 6 | Model comparison and per-attack evaluation | `python -m src.evaluation.compare` |
| 7 | Counterfeit source localization | `python -m src.localization.localizer` |
| 8 | Inspection-budget optimization | `python -m src.optimizer.inspection` |
| 9 | Grounded report and evidence-pack generation | `python -m src.genai.reports` |
| 10 | Factual-consistency evaluation | `python -m src.genai.consistency` |

Streamlit is intentionally not part of the default pipeline because it is an interactive blocking process.

## Verified Repository Structure

```text
pharmagraph-integrity/
  AGENTS.md
  README.md
  config.yaml
  pyproject.toml
  requirements.txt
  run_all.py
  src/
    config.py
    generator/
    ledger/
    graph/
    models/
    evaluation/
    localization/
    optimizer/
    genai/
  dashboard/
    app.py
    data_loader.py
    components/
    views/
  data/
    generated synthetic data, graph artifacts, model scores, and operational outputs
  results/
    generated metrics, reports, models, comparisons, and figures
  tests/
    pytest suite for source modules, orchestration, and dashboard helpers
```

The implemented dashboard views are stored under `dashboard/views/`, not `dashboard/pages/`, so Streamlit native multipage navigation is not used.

## Environment Requirements

Verified dependency file: [requirements.txt](requirements.txt).

Expected environment:

- Windows-compatible commands.
- Python 3.11.
- CPU-only execution.
- Local filesystem artifacts only.

Key packages listed in `requirements.txt` include:

- pandas
- numpy
- scikit-learn
- LightGBM
- PyTorch CPU
- PyTorch Geometric
- matplotlib
- Plotly
- Streamlit
- PyYAML
- requests
- pytest

## Setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For Windows Command Prompt, activate with:

```bat
.venv\Scripts\activate.bat
```

If execution policy blocks PowerShell activation, use Command Prompt activation or adjust the policy in a way appropriate for your machine.

## Dashboard

Launch the dashboard after artifacts exist:

```powershell
python -m streamlit run dashboard\app.py
```

The dashboard has seven implemented custom-navigation pages:

1. **Executive Overview** - artifact-driven summary of model performance, localization, inspection value, GenAI consistency, and pipeline status.
2. **Risk Intelligence** - GraphSAGE risk-score distribution, risk bands, frozen model comparison, confusion matrix, and operational attention queue.
3. **Batch Investigation** - selected-batch workspace for metadata, custody journey, violations, source leads, grounded reports, and safe packet export.
4. **Source Localization** - aggregate localization evaluation, expected-random comparison, operational lead exploration, and candidate-evidence analysis.
5. **Inspection Optimizer** - frozen budget-performance curves, operational inspection planning, and scenario comparison.
6. **GenAI Reports** - report browsing, evidence packs, claim audit, consistency metrics, and controlled corruption audit separation.
7. **System Health** - artifact availability, schema validation, reproducibility, environment checks, and prototype safety disclosures.

Risk scores are prioritization signals. Source candidates are investigative leads. Neither is proof of counterfeit activity, source responsibility, or misconduct.

## Focused and Full Tests

Focused orchestration tests:

```powershell
python -m pytest tests\test_run_all.py -q
```

Full suite:

```powershell
python -m pytest -q
```

If the local Windows temp or pytest cache directories have permission issues, the following verified form keeps pytest temporary output inside the repository and disables pytest cache writes:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_run_all.py -q --basetemp .pytest_tmp\run_all_nocache -p no:cacheprovider
.\.venv\Scripts\python.exe -m pytest -q --basetemp .pytest_tmp\full_nocache -p no:cacheprovider
```

Current verification result from the last full run:

```text
560 passed, 2 warnings
```

The warnings were dependency deprecation warnings from PyTorch JIT.

## Generated Data Artifacts

Current generated data artifacts include:

| Artifact | Description |
|---|---|
| `data/nodes.csv` | Synthetic supply-chain actors. Current row count: 300. |
| `data/supply_edges.csv` | Synthetic directed supply-chain connections. Current row count: 5,396. |
| `data/batches.csv` | Synthetic pharmaceutical batch metadata. Current row count: 2,000. |
| `data/events.csv` | Synthetic batch custody events. Current row count: 16,906. |
| `data/ledger.sqlite` | Local hash-chained event ledger. |
| `data/violations.csv` | Custody-rule violations. Current row count: 253. |
| `data/batch_features.csv` | Fair batch-level feature table. Current row count: 2,000; feature count: 59. |
| `data/batch_splits.csv` | Fixed train/validation/test split assignment. Current row count: 2,000. |
| `data/graph_data.pt` | PyTorch Geometric graph artifact. |
| `data/entity_index.csv` | Entity-to-graph-index mapping. |
| `data/entity_embeddings.pt` | Saved entity embeddings from GraphSAGE. |
| `data/batch_risk_scores.csv` | Frozen GraphSAGE operational risk scores. |
| `data/source_suspects.csv` | Operational source-lead rankings without ground-truth source fields. |
| `data/inspection_plan.csv` | Operational inspection queue without ground-truth outcome fields. |

The repository also contains generated research/evaluation-only artifacts used internally for training and evaluation. They are not operational dashboard outputs.

## Generated Result Artifacts

Current result artifacts include:

| Artifact | Description |
|---|---|
| `results/baselines.json` | Baseline model settings, metrics, difficulty gate, and feature-importance audit. |
| `results/baselines_table.csv` | Test metrics for baseline models. |
| `results/baseline_predictions.csv` | Baseline prediction artifact for evaluation. |
| `results/gnn_sage.json` | GraphSAGE configuration, validation metrics, test metrics, and quality checks. |
| `results/gnn_sage_predictions.csv` | GraphSAGE prediction artifact for evaluation. |
| `results/comparison.json` | Formal model comparison summary. |
| `results/comparison_table.csv` | Model comparison table. |
| `results/comparison.md` | Markdown model-comparison report. |
| `results/localization.json` | Source-localization aggregate metrics and selected scoring profile. |
| `results/localization_validation_profiles.csv` | Validation profile comparison. |
| `results/localization_rankings.csv` | Evaluation ranking artifact. |
| `results/optimization.json` | Inspection-budget optimization summary. |
| `results/interception_curve.csv` | Budget-interception curve. |
| `results/inspection_budget_summary.csv` | Strategy-level inspection-budget summary. |
| `results/genai_generation.json` | Grounded report generation summary. |
| `results/genai_eval.json` | Deterministic factual-consistency evaluation summary. |
| `results/genai_report_scores.csv` | Per-report consistency metrics. |
| `results/genai_claims.csv` | Per-claim consistency audit. |
| `results/reports/report_manifest.csv` | Generated report manifest. |
| `results/figures/*.png` | Generated figures for comparison, localization, optimization, and consistency evaluation. |

Some evaluation artifacts are intentionally not operational views because they contain hidden evaluation information. The dashboard data-access layer and System Health page classify those separately.

## Main Prototype Results

The values below are loaded from current frozen artifacts under `results/`.

### Dataset and Splits

From `data/graph_metadata.json` and `results/baselines.json`:

- Actor nodes: 300.
- Batch nodes: 2,000.
- Total graph entities: 2,300.
- Graph edges: 27,010.
- Batch feature count: 59.
- Train split: 1,200 batches, including 60 positive batches.
- Validation split: 400 batches, including 20 positive batches.
- Test split: 400 batches, including 20 positive batches.
- Project seed: 42.

### Model Comparison

From `results/comparison_table.csv` and `results/comparison.json`:

| Model | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| GraphSAGE | 0.8571 | 0.9000 | 0.8780 | 0.9583 |
| Random Forest | 0.8000 | 0.8000 | 0.8000 | 0.9330 |
| LightGBM | 0.7619 | 0.8000 | 0.7805 | 0.8979 |
| Rules Only | 0.3871 | 0.6000 | 0.4706 | 0.4180 |
| Majority | 0.0000 | 0.0000 | 0.0000 | 0.0500 |

The strongest non-GNN baseline in the current artifact is Random Forest. GraphSAGE has an absolute F1 difference of 0.0780 over that baseline in the fixed test comparison artifact.

The LightGBM Day 8 difficulty gate status is `pass` with F1 0.7805.

### Source Localization

From `results/localization.json`:

- Selected profile: `balanced`.
- Evaluation population: 20 counterfeit test batches.
- Candidate coverage: 1.0000.
- Top-1 accuracy: 0.6500.
- Top-3 accuracy: 0.9500.
- Top-5 accuracy: 1.0000.
- Mean reciprocal rank: 0.8042.
- Expected random MRR: 0.2428.

These are aggregate research metrics only. The README does not identify any hidden source node.

### Inspection Optimization

From `results/optimization.json` and `results/inspection_budget_summary.csv`:

- Test batch count: 400.
- Test positive count: 20.
- Best strategy in the current artifact: GraphSAGE.
- GraphSAGE interception at 1 percent budget: 0.2000.
- GraphSAGE interception at 5 percent budget: 0.8500.
- GraphSAGE interception at 10 percent budget: 1.0000.
- GraphSAGE normalized interception AUC: 0.9328.
- Budget to 50 percent interception: 3 percent.
- Budget to 80 percent interception: 4 percent.
- Budget to 100 percent interception: 9 percent.

These are frozen post-hoc test-set evaluation metrics. The operational inspection plan does not display batch-level ground-truth outcomes.

### Grounded Reports and Consistency

From `results/genai_generation.json` and `results/genai_eval.json`:

- Generation mode: `template`.
- Generated Day 13 report count: 5.
- Day 14 evaluated report count: 30.
- Total factual claims evaluated: 681.
- Verified factual claims: 681.
- Contradicted factual claims: 0.
- Unsupported factual claims: 0.
- Macro factual consistency rate: 1.0000.
- Micro factual consistency rate: 1.0000.
- Mean citation coverage rate: 1.0000.
- Controlled corruption audit detection rate: 1.0000.
- Controlled corruptions are excluded from primary real-report metrics.
- LLM judge used: false.

Template-mode consistency validates the grounding and checking pipeline. It should not be interpreted as evidence that unconstrained provider-generated LLM reports are hallucination-free.

## Reproducibility

Reproducibility controls verified in the repository:

- Central project seed: `project.seed: 42` in `config.yaml`.
- Fixed split ratios: 60 percent train, 20 percent validation, 20 percent test.
- CPU-only execution preserved by project rules and `run_all.py` subprocess environment.
- Model and pipeline settings are stored in `config.yaml`.
- `run_all.py` runs mandatory stages in dependency order.
- Test selection and model/profile selection protocols are recorded in result JSON files.
- System Health validates artifact availability and schema state from local files.

The current result set represents one frozen prototype run. Multi-seed confirmation remains future research work.

## Template Fallback and Grounding Behavior

The configured GenAI mode is:

```yaml
genai:
  mode: "template"
```

Template mode requires no network access, API key, model download, or external service. The report generator builds evidence packs from local operational artifacts and renders evidence-cited investigation reports. The deterministic consistency checker verifies cited factual claims against each evidence pack; it does not use an LLM as a judge.

The LLM client also contains OpenAI-compatible and Ollama modes, but those are not required for the default local workflow.

## Safety Interpretation

- Risk scores are prioritization signals for review.
- Inspection plans are operational triage aids.
- Source candidates are investigative leads.
- Grounded reports summarize cited local evidence.
- None of these outputs prove counterfeit activity, source responsibility, misconduct, or regulatory liability.

All results are from a synthetic benchmark. Real-world use would require external validation, domain review, prospective evaluation, governance, security review, and regulatory approval.

## Synthetic-Data Limitations

- The dataset is synthetic and generated locally.
- Current metrics are from one prototype seed.
- The test set contains 400 batches and 20 positive batches.
- Some per-attack groups have small support.
- Attack categories can overlap.
- Inspection cost is treated as equal per batch.
- Source-localization scoring is a heuristic fusion of learned and operational evidence.
- Human clarity evaluation for reports is not included.
- Actual provider-generated LLM reports require separate evaluation.

## Troubleshooting

### Wrong working directory

Run commands from the repository root. The root should contain:

```text
AGENTS.md
config.yaml
run_all.py
src/
dashboard/
tests/
```

If `run_all.py` reports repository-root validation failure, change into the repository root and rerun:

```powershell
cd C:\Users\darsh\Desktop\pharmagraph-integrity
python run_all.py
```

### Inactive virtual environment

If `pytest`, `streamlit`, `torch`, or `lightgbm` cannot be imported, activate the virtual environment and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Port 8501 already in use

Streamlit uses port 8501 by default. Use a different port:

```powershell
python -m streamlit run dashboard\app.py --server.port 8502
```

### Missing generated artifacts

If the dashboard opens but sections show missing artifacts, run the pipeline first:

```powershell
python run_all.py
```

Do not create fake data or result files to satisfy dashboard readiness checks.

### Slow first load of System Health

The System Health page validates many local artifacts and computes hashes for allowed files. The first load can be slower than ordinary dashboard page navigation. Later interactions should be faster because Streamlit caches safe read-only loaders.

## Five-Minute Private Demonstration Sequence

1. Open the dashboard with `python -m streamlit run dashboard\app.py`.
2. Start on **Executive Overview** to show the overall pipeline, key metrics, and limitations.
3. Move to **Risk Intelligence** to show risk-score distribution, model comparison, and the operational attention queue.
4. Open **Batch Investigation** and select a high-risk batch to show custody events, violations, source leads, and the grounded report viewer.
5. Open **Source Localization** to show aggregate Top-k performance and operational lead exploration.
6. Open **Inspection Optimizer** to show the budget curve and operational inspection plan.
7. Open **GenAI Reports** to show evidence packs, claim checks, and the controlled corruption audit.
8. End on **System Health** to show artifact readiness, reproducibility checks, and safety constraints.

This sequence is intended for a private academic demonstration using synthetic data only.

## Demonstration Evidence

Completion evidence is documented in [`docs/COMPLETION_EVIDENCE.md`](docs/COMPLETION_EVIDENCE.md).

- Recorded video: intentionally omitted.
- Replacement: reproducible live demonstration and documented completion evidence.
- Dashboard command: `streamlit run dashboard/app.py`.

## Academic Use and Citation Placeholder

This repository is an MTech research prototype. No publication venue, DOI, peer-reviewed citation, or external release status is specified in the repository. If this work is cited before publication, use a local placeholder such as:

```text
Darshan Taskar, PharmaGraph-Integrity: Graph AI and grounded reporting for synthetic pharmaceutical supply-chain integrity, MTech CSE research prototype, 2026.
```

Replace this placeholder only after publication or institutional approval.

## License Status

No `LICENSE` file is currently present in the repository. The license is therefore not specified by the repository contents.

## Patent/IPR Privacy Warning

The project documentation frames this as an MTech research prototype intended for academic description. No patent filing status or intellectual-property release status is specified in the repository. Before public release, publication, screenshots, demos, or repository sharing, confirm what can be disclosed with the relevant academic or institutional process. Do not publish private patent/IPR-sensitive notes or unpublished claims without approval.

## Safety Interpretation

Risk scores and ranked source candidates are investigative prioritization signals, not proof of counterfeit activity, causal responsibility, or misconduct.
