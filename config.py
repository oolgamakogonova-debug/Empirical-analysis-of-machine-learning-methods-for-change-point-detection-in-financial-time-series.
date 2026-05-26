import os

import torch


SEED = 42
WINDOW = 50
N_SERIES = 3000

NOISES = ["white", "pink", "red", "blue", "black"]
ALPHAS = [3.0, 5.0, 10.0]
HORIZONS = [1, 2, 5, 10]

ALL_CONFIGS = [
    (noise, alpha, horizon)
    for noise in NOISES
    for alpha in ALPHAS
    for horizon in HORIZONS
]

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def get_device(gpu_id=None):
    if gpu_id is not None and torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
        return f"cuda:{gpu_id}"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def get_csv_path(noise, alpha, horizon):
    return f"{RESULTS_DIR}/{noise}_a{alpha}_h{horizon}.csv"
