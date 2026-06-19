# PharmaGraph-Integrity Prototype Completion Evidence

## Completion Decision

The technical 18-day PharmaGraph-Integrity prototype is complete based on the
repository's implemented pipeline, generated local artifacts, final summary,
dashboard pages, and automated test suite.

The optional recorded demo video was intentionally waived and replaced by
reproducible live-demo evidence. The waiver is internal to this repository's
completion evidence and does not claim approval from a university, supervisor,
reviewer, funding body, competition, or submission portal.

The prototype remains a synthetic-data, CPU-only research prototype. Risk scores
are prioritization signals, and ranked source candidates are investigative
leads. Neither is proof of counterfeit activity, causal responsibility, or
misconduct. The system is not for production or regulatory use.

## Technical Evidence

| Evidence item | Verified repository evidence |
|---|---|
| Root pipeline command | `python run_all.py` |
| Expected pipeline success condition | `run_all.py` prints `Stages completed: 10 / 10`, `Result: SUCCESS`, and exits with code `0` when all mandatory stages complete. |
| Full automated test command | From an activated project environment: `python -m pytest -q` |
| Dashboard launch command | `streamlit run dashboard/app.py` |
| Final results exporter command | `python -m src.evaluation.export_results` |
| README availability | `README.md` exists at the repository root. |
| Final summary availability | `results/final_summary.md` exists and is generated from frozen local result artifacts. |
| Dashboard inventory | `dashboard/views/` contains Executive Overview, Risk Intelligence, Batch Investigation, Source Localization, Inspection Optimizer, GenAI Reports, and System Health views. |

The one-command pipeline is documented in `run_all.py` and uses the current
Python interpreter, CPU-only subprocess environment settings, and the repository
root as the working directory. It does not launch Streamlit automatically.

## Live Demo Procedure

1. Run `python run_all.py`.
   - Expected visible behaviour: the terminal prints each mandatory pipeline
     stage in order, then reports `Stages completed: 10 / 10`, `Result:
     SUCCESS`, and exits with code `0`.
2. Launch `streamlit run dashboard/app.py`.
   - Expected visible behaviour: the custom PharmaGraph-Integrity dashboard
     opens with the sidebar navigation and no duplicate native Streamlit pages.
3. Open Executive Overview.
   - Expected visible behaviour: aggregate model, localization, inspection,
     GenAI consistency, artifact-readiness, and limitation panels are visible
     using local generated artifacts.
4. Open Risk Intelligence.
   - Expected visible behaviour: risk-score filters, risk distribution, model
     comparison, confusion-matrix summary, and operational attention queue are
     visible without displaying hidden labels or protected outcomes.
5. Select a batch in Batch Investigation.
   - Expected visible behaviour: the selected batch command bar, operational
     metadata, custody journey, violations, source leads, and available grounded
     report panels update for that batch without presenting a counterfeit
     verdict.
6. Review Source Localization.
   - Expected visible behaviour: aggregate localization metrics, expected-random
     comparison, operational lead filters, recurrent suspect-node summaries, and
     candidate evidence components are visible without exposing protected source
     identities.
7. Change the inspection budget in Inspection Optimizer.
   - Expected visible behaviour: the research budget curve, selected-budget
     comparison cards, operational planning queue, and scenario comparison
     update while keeping batch-level ground truth hidden.
8. Open a grounded report and citation evidence in GenAI Reports.
   - Expected visible behaviour: a generated investigation report, consumer
     summary, evidence pack, citation-linked evidence explorer, claim audit, and
     controlled corruption audit are available from local artifacts.
9. Finish with System Health.
   - Expected visible behaviour: pipeline readiness, artifact integrity,
     reproducibility, environment, safety, and limitations tabs are visible.
     Restricted evaluation artifacts are identified separately and hidden labels
     are not displayed.

## Video Waiver

The recorded demo video was intentionally omitted. Demonstration readiness is
instead supported by a successful fresh end-to-end pipeline execution,
automated tests, manual dashboard verification, a documented live-demo
procedure, and reproducible local result artifacts. A live demonstration can be
performed from the repository using the documented commands.

## Remaining External Requirements

A video would still be required if explicitly demanded by a guide, university,
competition, funding body, or submission portal.

This document does not create or imply external approval. It records the local
technical closure evidence for the repository's synthetic, CPU-only research
prototype.
