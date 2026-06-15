# PharmaGraph-Integrity

PharmaGraph-Integrity is an MTech CSE research prototype for pharmaceutical supply chain integrity risk detection, counterfeit source localization, and risk-based inspection optimization.

## Core Idea

The pharmaceutical supply chain is modeled as a graph of manufacturers, distributors, warehouses, and pharmacies. Synthetic batch movement data is generated locally. Integrity attacks are injected into the graph, and Graph Neural Networks are used to detect risky nodes, edges, and batches.

## Tech Stack

- Python 3.11
- PyTorch CPU
- PyTorch Geometric
- NetworkX
- pandas
- scikit-learn
- LightGBM
- Streamlit
- pytest

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt