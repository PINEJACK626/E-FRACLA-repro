# E-FRACLA Reproducibility Package

This repository provides a reference implementation of the E-FRACLA framework used in our manuscript. It includes the core model components, baseline implementations, training workflow, and a lightweight demonstration experiment that allows users to verify the methodological correctness, training protocol, and continual learning evaluation workflow in a resource-efficient manner.



## What is included

This package contains:

1. **A fully runnable demonstration experiment** on a synthetic temporal fraud graph, illustrating 
   the complete continual learning workflow used in the manuscript.
2. **Implementation of the E-FRACLA framework**, including:
   - role-aware Mixture-of-Experts (MoE),
   - replay buffer with prioritized sampling,
   - KS-based adaptive drift detector.
3. **Baseline implementations** corresponding to the seven models evaluated in the manuscript:
   RB, XGBoost-Fraud, FraudGAT, DGAT, EWC-GCN, CGIL-type, and TWP-GNN-type.
4. **Unified training and evaluation scripts**, supporting ACC, F1, BWT, and FWT metrics.
5. **Configuration files** (`configs/*.yaml`) that define experiment settings and model parameters.

This package enables users to examine the full learning pipeline without requiring access to 
proprietary datasets. The same codebase was used for the real-data experiments 
in the manuscript, with different data loaders and preprocessing modules.

### Baseline sources

The baseline implementations in this repository follow the methodological formulations of the 
following representative works:

- RB: Bolton & Hand, *Statistical Science*, 2002
- XGBoost-Fraud: Chen & Guestrin, *KDD*, 2016
- FraudGAT (static GNN): Veličković et al., *ICLR*, 2018
- DGAT (dynamic GNN): Rao et al., *TKDE*, 2022
- EWC-GCN (continual learning): Kirkpatrick et al., *PNAS*, 2017
- CGIL-type: Su et al., *ICLR*, 2024
- TWP-GNN-type: He et al., *ICLR*, 2024

Each baseline implementation in this package corresponds to the models evaluated in our manuscript.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.run_demo --config configs/demo.yaml
```

Outputs (logs + metrics) are written to `results/`.

The same training pipeline was used in the real-data experiments in the manuscript, with only 
the data loader replaced accordingly.

## Repository structure

~~~text
efracla_repro/
  src/
    models/              # E-FRACLA components (MoE, drift detection, replay buffer)
    data/                # Synthetic temporal graph generator
    utils/               # Metrics and helper utilities
    train.py             # Unified training workflow

  baselines/
    rb.py                # Rule-Based baseline
    xgb.py               # XGBoost baseline
    gat.py               # GAT-based baseline
    dgat.py              # Dynamic GAT
    ewc.py               # EWC-GCN
    cgil.py              # CGIL-type baseline
    twpgnn.py            # TWP-GNN-type baseline

  configs/               # YAML configuration files
  scripts/               # Execution scripts (incl. demo script)
  results/               # Logs and evaluation outputs
  requirements.txt
  LICENSE
  README.md
~~~



## Baseline correspondence to the manuscript

The following files correspond to the baseline models evaluated in our manuscript:

- `rb.py`: Rule-Based heuristic method.
- `xgb.py`: XGBoost-Fraud baseline (tree-based boosting).
- `gat.py`: Static Graph Attention Network baseline.
- `dgat.py`: Dynamic GAT with temporal window learning.
- `ewc.py`: EWC-GCN continual learning baseline.
- `cgil.py`: Memory-based dynamic GNN following CGIL-style formulations.
- `twpgnn.py`: Time-aware propagation GNN following TWP-GNN-style formulations.

These implementations follow the methodological principles described in their corresponding 
original publications.

## Code and Data Availability

The implementation provided in this repository illustrates the complete training and evaluation
pipeline of the E-FRACLA framework. Due to data privacy and platform restrictions, the original
transaction datasets used in the manuscript cannot be redistributed.

Upon acceptance of the manuscript, we will release the full data preprocessing scripts,
dataset loaders, and configuration files required to reproduce the real-data experiments
reported in the paper.

## License

This project is released under the MIT License.

