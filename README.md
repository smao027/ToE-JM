# ToE-JM

A research repository for longitudinal-survival modeling, including synthetic data generation, simulation experiments, and real-data pipelines.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Usage](#usage)
  - [Run Simulation Experiments](#run-simulation-experiments)
  - [Run ADNI Experiments](#run-adni-experiments)
  - [Run PBC Experiments](#run-pbc-experiments)
- [Data](#data)
  - [Synthetic Data](#synthetic-data)
  - [Real Data](#real-data)
- [Outputs](#outputs)
- [Configuration Notes](#configuration-notes)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [License](#license)

---

## Overview

This repository contains code for **ToE-JM** and related longitudinal-survival modeling experiments. It supports:

- synthetic data generation under controlled experimental settings
- simulation-based model training and evaluation
- real-data pipelines for datasets such as **ADNI** and **PBC**
- saving trained models, results, and plots for later analysis

The project is designed to facilitate reproducible experiments under different settings such as random seeds, censoring rates, visit-time designs, and model hyperparameters.

---

## Features

- Synthetic longitudinal-survival data generation
- Simulation experiments with configurable seeds and censoring rates
- Real-data experiment pipelines
- Transformer-based modeling components
- Automated experiment scripts using Bash
- Saving model checkpoints, plots, and evaluation results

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
```

### Folder Overview

- `data/` stores generated synthetic datasets and processed data files.
- `Functions/` contains utility functions, loss functions, evaluation metrics, and helper code.
- `main/` contains the main scripts for model training, evaluation, and experiment execution.
- `Models/` contains model definitions.
- `plots/` stores generated figures such as loss curves and other visual outputs.
- `Results/` stores experiment results and summaries.
- `Saved_models/` stores trained model checkpoints.
- `Simulations/` contains scripts for generating synthetic longitudinal-survival data.
- `ToE_environment.yml` defines the recommended conda environment for reproducing the project.

---

## Environment Setup

### Recommended Setup

The easiest way to recreate the environment is:

```bash
conda env create -f ToE_environment.yml
conda activate ToE_environment
```

### Notes

- Make sure `conda` is installed before creating the environment.
- If package resolution fails, check whether the required channels are available in your conda configuration.
- After activating the environment, you may verify the setup by checking the installed package versions.

---

## Usage

### Run Simulation Experiments

To run the simulation experiments:

```bash
cd main
bash run_toe.sh
```

This script will automatically:

- generate synthetic data under the specified settings
- train the selected model
- evaluate the model
- save experiment outputs such as results and model checkpoints

### Run ADNI Experiments

```bash
cd main
bash run_adni.sh
```

### Run PBC Experiments

```bash
cd main
bash run_pbc.sh
```

---

## Data

This repository supports both **synthetic data experiments** and **real-data pipelines**.

### Synthetic Data

Synthetic datasets are generated under controlled settings to evaluate model performance across different:

- random seeds
- censoring rates
- visit-time designs
- model configurations

The simulation scripts are located in:

```bash
Simulations/
├── data_simulation_JM.py
└── data_simulation_toe.py
```

Generated datasets are stored in:

```bash
data/
```

A typical simulated dataset file follows the naming convention:

```bash
sim_{SOURCE}_{N}_{VISIT_TYPE}_{SEED}.csv
```

where:

- `SOURCE` denotes the data-generating mechanism or simulation setting
- `N` is the number of subjects
- `VISIT_TYPE` specifies the visit-time design
- `SEED` is the random seed used for reproducibility

For example,

```bash
sim_ToE_1000_all_1.csv
```

indicates a dataset:

- generated under the `ToE` setting
- with `1000` subjects
- using the `all` visit-type setting
- with random seed `1`

Synthetic data can be regenerated at any time using the scripts in `Simulations/`.

### Real Data

The repository also includes real-data pipelines, such as:

```bash
main/
├── adni.py
└── pbc.py
```

These scripts provide dataset-specific workflows for preprocessing, model fitting, and evaluation.

**Note:** Real datasets may require separate access permissions and may not be distributed directly in this repository.

---

## Outputs

During experiments, the repository may generate outputs in the following directories:

- `Results/` for experiment results and summaries
- `Saved_models/` for trained model checkpoints
- `plots/` for generated figures such as loss curves or other visualizations
- `data/` for generated synthetic datasets

The exact outputs depend on the selected script and configuration.

---

## Configuration Notes

The experiment scripts can be edited to change settings such as:

- random seeds
- censoring rate
- visit type
- model choice
- number of epochs
- batch size
- transformer dimensions
- number of attention heads
- number of decoder layers

For example, `main/run_toe.sh` controls the simulation workflow and can be customized to test different settings.

---

## Reproducibility

To reproduce the main simulation experiments:

```bash
conda activate ToE_environment
cd main
bash run_toe.sh
```

For real-data experiments, use:

```bash
conda activate ToE_environment
cd main
bash run_adni.sh
```

or

```bash
conda activate ToE_environment
cd main
bash run_pbc.sh
```

Using fixed random seeds in the provided scripts helps ensure reproducibility across runs.

---

## Citation

If you use this repository in your research, please cite the corresponding paper or project documentation.

A citation entry can be added here once the manuscript or preprint is available.

---

## License

This project is distributed under the terms specified in the `LICENSE` file.