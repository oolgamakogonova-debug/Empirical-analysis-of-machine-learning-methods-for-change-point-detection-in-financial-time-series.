# Empirical analysis of machine learning methods for change-point detection in financial time series

This repository contains the source code and experimental artefacts for the research project on machine-learning-based change-point detection in synthetic financial-type time series.

## Project structure

- `config.py` — experiment configuration and parameter grids.
- `data.py` — synthetic data generation and dataset construction.
- `models.py` — implemented ML models: LSTM, GRU, Transformer, TFT-style, PatchTST-style, Mamba-style, and XGBoost.
- `train.py` — training and evaluation routines.
- `stage_b_*.py` — prediction horizon and relaxation-window experiments.
- `stage_c_*.py` — noise-intensity and time-step sensitivity experiments.
- `stage_g_*.py` — inter-transition interval statistics and regime classification.
- `merge_*.py` — aggregation scripts for experimental results.
- `*.csv` — aggregated experimental results.
- `all_png_from_all_folders_FIXED_ENGLISH.pdf` — generated visualisations.

## Main experiments

The project contains three experimental stages:

1. Inter-transition interval statistics and regime classification.
2. Prediction horizon and relaxation-window dependence.
3. Noise-intensity and time-step sensitivity.

The detailed supervised grid experiments use a GRU detector. The pipeline also implements LSTM, Transformer, TFT-style, PatchTST-style, Mamba-style, and XGBoost models for future comparison.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt