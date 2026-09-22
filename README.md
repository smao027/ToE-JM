# ToE-JM

Code for joint longitudinal–survival modeling with ToE-JM (`ToE`, implemented by `Transformer3`) and TransformerJM (`JM`, implemented by `Transformer1`). The repository contains simulation experiments and separate ADNI and PBC2 workflows.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Repository Structure](#repository-structure)
- [Environment Setup](#environment-setup)
- [Usage](#usage)
  - [Simulation Experiments](#simulation-experiments)
  - [ADNI Experiments](#adni-experiments)
  - [PBC2 Experiments](#pbc2-experiments)
- [Data](#data)
- [Outputs](#outputs)
- [Configuration Notes](#configuration-notes)
- [Reproducibility](#reproducibility)
- [Citation](#citation)
- [License](#license)

## Overview

The simulation code compares ToE-JM and TransformerJM under configurable data-generating mechanisms, censoring rates, visit-time schemes, and random seeds. The real-data code trains and evaluates the models on ADNI and PBC2 using cross-validation. `SOURCE` selects the simulation data-generating mechanism; `MODEL_LIST` selects the fitted model.

## Features

- Synthetic longitudinal and survival data generation for linear (`OPT="none"`) and nonlinear (`OPT="nonlinear"`) simulation settings.
- Automated training and dynamic-prediction evaluation across censoring rates and visit-time schemes.
- ADNI and PBC2 training and evaluation with repeated cross-validation.
- Saved metrics, optional attention arrays, and real-data model checkpoints.

## Repository Structure

```text
ToE-JM/
├── Functions/                  # Tensor utilities, losses, metrics, and helpers
│   ├── loss.py
│   ├── metrics.py
│   ├── util.py
│   └── wheel.py
├── Models/
│   └── Gate.py               # Transformer1 (JM) and Transformer3 (ToE)
├── Simulations/
│   ├── data_simulation_JM.py
│   └── data_simulation_toe.py
├── main/
│   ├── ToE-JM_main.py        # Simulation training and evaluation
│   ├── run_simulation_JM.sh
│   ├── run_simulation_ToE.sh
│   ├── adni.py
│   ├── pbc.py
│   ├── eval.py               # Real-data evaluation helpers
│   ├── run_adni.sh
│   └── run_pbc.sh
├── Results/                   # Plotting and result-processing scripts
├── ToE_environment.yml
├── README.md
└── LICENSE
```

The `data/`, `plots/`, and `Saved_models/` directories hold inputs or generated outputs and may be absent from a clean source download.

## Environment Setup

From the repository root, create the Conda environment and output directories:

```bash
conda env create -f ToE_environment.yml
mkdir -p data Results plots Saved_models
```

The shell scripts invoke `conda run -n ToE_environment`. The model code uses CUDA explicitly, so running the supplied training workflows requires a compatible GPU and CUDA-enabled PyTorch. Python programs use paths relative to `main/`; use the shell scripts below or run the programs from that directory.

## Usage

Run these commands from the repository root.

### Simulation Experiments

```bash
bash main/run_simulation_ToE.sh
bash main/run_simulation_JM.sh
```

Both scripts call `main/ToE-JM_main.py`. As currently default configured, both use `SOURCE="ToE"`, 1,000 subjects, seeds 1–100, censoring settings 0.2/0.4/0.6, visit-time schemes `all`/`binomial`/`continuous`, and the linear setting (`OPT="none"`). The ToE script fits `MODEL_LIST=("ToE")` with one decoder layer; the JM script fits `MODEL_LIST=("JM")` with seven decoder layers. Set `OPT="nonlinear"` in a script to run the nonlinear setting.


### ADNI Experiments

```bash
bash main/run_adni.sh
```

The current script fits `JM` over seeds 1–10 with 10-fold cross-validation. Edit `MODEL_LIST`, `SEEDS`, or `FOLD` in the script for a different run. Place the input at `data/df_adni.csv` before running it.

### PBC2 Experiments

```bash
bash main/run_pbc.sh
```

The current script fits `ToE` over seeds 1–10 with 10-fold cross-validation and landmark time 3.5 years. Edit the script variables to change the model, seeds, folds, landmark time, or hyperparameters. Place the input at `data/pbc.csv` before running it.

## Data

### Synthetic Data

The generators are in `Simulations/`. The optional CSV-generation step writes files under `data/` using this naming pattern:

```text
sim_ToE_{I}_{visit_type}_{censor_rate}_{opt}_{seed}.csv
```

For example, `sim_ToE_1000_binomial_0.4_nonlinear_1.csv` denotes 1,000 subjects, binomial visit selection, the 0.4 censoring setting, nonlinear generation, and seed 1. The simulation training program generates data in memory; an existing CSV is not its training input.

### Real Data

The ADNI and PBC2 workflows expect `data/df_adni.csv` and `data/pbc.csv`, respectively. These restricted datasets are not included here. Their scripts perform dataset-specific preprocessing and cross-validation.

## Outputs

- Simulation metrics append to `Results/ToE_summary_metric_<censor>.csv`; rows record model, seed, simulation option, visit scheme, and metric arrays.
- The simulation loss plot is written to `plots/loss.png` and overwritten by later runs. Set `SAVE_ATTN=true` in a simulation wrapper to write attention arrays under `Results/attn/`.
- ADNI metrics append to `Results/adni_summary_metrics_longg.csv`.
- PBC2 metrics append to `Results/pbc_cv_<start>.csv`; some evaluation paths also write fold-prediction CSVs.
- Real-data checkpoints are saved as `Saved_models/model_<source>_<model>_<seed>_fold_<fold>.pth` during cross-validation.

Metric CSVs are append-only: rerunning a seed can create duplicate rows. Select the intended run before computing summary statistics.

## Configuration Notes

Edit the variables near the top of each Bash script to select random seeds, the fitted model, censoring settings, visit-time schemes, epochs, batch size, and model dimensions. `OPT="none"` and `OPT="nonlinear"` select the two simulation settings supported by `ToE-JM_main.py`. `SOURCE` and `MODEL_LIST` have different roles: the former chooses the generator, while the latter chooses the fitted model.

## Reproducibility

Record the script settings, code version, completed seed IDs, and data source alongside reported results. Repeated real-data cross-validation uses seeds 1–10 in the current scripts; within each seed, out-of-fold predictions from the 10 test folds are pooled before the final AUC and Brier score are computed. The sample standard deviation across seed-level results is therefore different from the standard deviation across individual folds.

The repository does not automatically consolidate hardware details or aggregate runtime and peak memory across runs. Do not infer a reported number of completed simulations from a shell script's configured seed range.

## Citation

If you use this repository, cite the associated ToE-JM manuscript or project documentation when available.

## License

See [LICENSE](LICENSE) for the license terms.
