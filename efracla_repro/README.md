# E-FRACLA Reproducibility Package (Reviewer-Facing)

This repository provides a reference implementation of the E-FRACLA framework used in our manuscript. 
It includes the core model components, baseline implementations, training workflow, and a lightweight 
synthetic demonstration that allows reviewers to verify the methodological correctness, training 
protocol, and continual learning evaluation pipeline in a resource-efficient manner.


## What is included

1. **End-to-end runnable demo** on a **synthetic temporal fraud graph** (windowed continual learning).
2. **Model & pipeline code** for:
   - **E-FRACLA (demo implementation)**: role-aware MoE + replay buffer + KS-based drift detection.
   - **Baselines (demo implementations)**: RB, XGBoost(-style), GAT, DGAT, EWC-GCN, CGIL (mapped), TWP-GNN (mapped).
3. **Configurations** (`configs/*.yaml`) and **scripts** (`scripts/`) to reproduce the demo.

> **Important note**: The synthetic demo is designed so reviewers can execute the full pipeline quickly and verify the *methodology, training protocol, and metrics computation* (ACC/F1/BWT/FWT) without requiring access to large proprietary transaction logs.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.run_demo --config configs/demo.yaml
```

Outputs (logs + metrics) are written to `results/`.

## Repository structure

- `src/` core pipeline: data generation/loading, models, replay buffer, drift detection, training loop.
- `baselines/` baseline implementations.
- `configs/` experiment configs.
- `scripts/` CLI entrypoints.
- `data/` placeholder for processed datasets (not included here).

## How baselines map to the paper

- **RB**: heuristic thresholding.
- **XGBoost-Fraud**: uses `xgboost` if available; otherwise falls back to scikit-learn GBDT with the same interface.
- **FraudGAT**: static GAT trained on each window's graph.
- **DGAT**: windowed dynamic training with shared weights across windows.
- **EWC-GCN**: EWC regularization applied to a lightweight graph encoder.
- **CGIL**: mapped to a **contrastive incremental** variant inspired by Pres-style memory-based DGNN.
- **TWP-GNN**: mapped to a **time-aware propagation** variant inspired by MaskDGNN-style temporal masking.

## License

Academic/research use (see `LICENSE`).
