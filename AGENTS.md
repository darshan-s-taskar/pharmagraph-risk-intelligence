# AGENTS.md

This is an MTech research prototype: a Graph Neural Network + Generative AI system for pharmaceutical supply chain integrity.

Project title:
PharmaGraph-Integrity

Core tasks:
- Risk detection
- Counterfeit source localization
- Inspection optimization
- Grounded GenAI investigation reports

Rules:
- CPU only, no GPU.
- No cloud dependency for core system.
- All data is synthetic and generated locally.
- Every random process must accept a seed from config.yaml.
- All parameters live in config.yaml, never hardcoded.
- Every module gets pytest tests.
- Use pandas, PyTorch Geometric, LightGBM, Streamlit.
- Keep functions small with docstrings.
- This code will be described in a research paper.
- Do not build the whole project at once.
- Implement one day/phase at a time.
- Never add blockchain, IoT, digital twin, federated learning, or computer vision modules.