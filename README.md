# ToE-JM

A research repository for longitudinal-survival modeling with simulation experiments and real-data pipelines.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Usage](#usage)
  - [Run Simulation Experiments](#run-simulation-experiments)
  - [Run ADNI Experiments](#run-adni-experiments)
  - [Run PBC Experiments](#run-pbc-experiments)
- [Data](#data)
- [Outputs](#outputs)
- [Configuration Notes](#configuration-notes)
- [License](#license)

---

## Overview

This repository contains code for **ToE-JM** and related longitudinal-survival modeling experiments. It supports:

- **synthetic data generation**
- **simulation-based model training and evaluation**
- **real-data pipelines** for datasets such as **ADNI** and **PBC**
- **saving trained models, results, and plots**

The project is organized to support reproducible experiments under different settings such as random seeds, censoring rates, visit-time designs, and model hyperparameters.

---

## Repository Structure

The repository is organized as follows:

```bash
ToE-JM/
├── data/                   # Simulated or processed datasets
├── Functions/              # Utility, loss, metric, and helper functions
│   ├── loss.py
│   ├── metrics.py
│   ├── util.py
│   └── wheel.py
├── main/                   # Main training, evaluation, and experiment scripts
│   ├── adni.py
│   ├── eval.py
│   ├── JM_main.py          # Main script for simulation data experiments
│   ├── pbc.py
│   ├── run_adni.sh         # Bash script for ADNI experiments
│   ├── run_pbc.sh          # Bash script for PBC experiments
│   └── run_toe.sh          # Bash script for simulation experiments
├── Models/                 # Model definitions
│   ├── Gate.py
│   └── __init__.py
├── plots/                  # Output figures such as loss curves
├── Results/                # Saved experiment results
├── Saved_models/           # Trained model checkpoints
├── Simulations/            # Scripts for synthetic data generation
│   ├── data_simulation_JM.py
│   └── data_simulation_toe.py
├── ToE_environment.yml     # Conda environment configuration
├── README.md               # Project documentation
├── LICENSE
└── __init__.py