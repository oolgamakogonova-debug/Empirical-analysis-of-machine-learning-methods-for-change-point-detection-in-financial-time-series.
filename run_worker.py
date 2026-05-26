import argparse
import gc
import os
import time

import numpy as np
import pandas as pd
import torch

from config import N_SERIES, SEED, WINDOW, get_csv_path, get_device
from data import generate_dataset, prepare_data
from models import FAST_MODELS, SLOW_MODELS
from train import calc_metrics, save_results, train_torch, train_xgb


def run_one(noise, alpha, horizon, gpu_id=0, mamba_only=False):
    device = get_device(gpu_id)
    csv_path = get_csv_path(noise, alpha, horizon)

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if "cuda" in str(device):
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

    if mamba_only:
        need = {"Mamba"}
    else:
        need = set(FAST_MODELS.keys()) | {"XGBoost"}

    old_df = None

    if os.path.exists(csv_path):
        old_df = pd.read_csv(csv_path, index_col=0)
        have = set(old_df.index) & need
        remaining = need - have

        if not remaining:
            print(f"  SKIP: all models are already computed for {csv_path}")
            return

        print(f"  Models to compute: {remaining}")
    else:
        remaining = need

    print(f"\n{'=' * 60}")
    print(f"  GPU={gpu_id} device={device}")
    print(f"  noise={noise} alpha={alpha} horizon={horizon}")

    if mamba_only:
        print("  Mode: Mamba only")
    else:
        print("  Mode: fast models")

    print(f"{'=' * 60}")

    t0 = time.time()
    print("[1] Generating data...", flush=True)
    all_x = generate_dataset(N_SERIES, alpha, noise)
    print(f"    {time.time() - t0:.1f}s")

    t0 = time.time()
    print("[2] Preparing data...", flush=True)
    data = prepare_data(all_x, horizon, WINDOW)

    del all_x
    gc.collect()

    print(f"    {time.time() - t0:.1f}s")

    print("[3] Training...")
    results = {}

    if mamba_only:
        if "Mamba" in remaining:
            print("\n  === Mamba ===")

            try:
                model_cls = SLOW_MODELS["Mamba"]
                model = model_cls()

                model, auc, sec = train_torch(
                    "Mamba",
                    model,
                    data,
                    device,
                    epochs=50,
                    bs=256,
                    lr=1e-3,
                    patience=10,
                )

                metrics = calc_metrics(model, data, "torch", device)
                metrics["train_time"] = round(sec, 1)
                results["Mamba"] = metrics

                old_df = save_results(csv_path, results, old_df)

                del model

            except Exception as error:
                print(f"    ERROR Mamba: {error}")

                results["Mamba"] = {
                    "threshold": 0,
                    "precision": 0,
                    "recall": 0,
                    "f1": 0,
                    "roc_auc": 0,
                    "pr_auc": 0,
                    "mcc": 0,
                    "train_time": 0,
                }

                old_df = save_results(csv_path, results, old_df)

            if "cuda" in str(device):
                torch.cuda.empty_cache()

            gc.collect()

    else:
        for name, model_cls in FAST_MODELS.items():
            if name not in remaining:
                print(f"\n  --- {name} --- SKIP: already computed")
                continue

            print(f"\n  === {name} ===")

            try:
                model = model_cls()
                model, auc, sec = train_torch(name, model, data, device)

                metrics = calc_metrics(model, data, "torch", device)
                metrics["train_time"] = round(sec, 1)

                results[name] = metrics

                del model

            except Exception as error:
                print(f"    ERROR {name}: {error}")

                results[name] = {
                    "threshold": 0,
                    "precision": 0,
                    "recall": 0,
                    "f1": 0,
                    "roc_auc": 0,
                    "pr_auc": 0,
                    "mcc": 0,
                    "train_time": 0,
                }

            if "cuda" in str(device):
                torch.cuda.empty_cache()

            gc.collect()

            old_df = save_results(csv_path, results, old_df)

        if "XGBoost" in remaining:
            print("\n  === XGBoost ===")

            try:
                xgb_model, sec = train_xgb(data, device)

                metrics = calc_metrics(xgb_model, data, "xgboost", device)
                metrics["train_time"] = round(sec, 1)

                results["XGBoost"] = metrics

                del xgb_model

            except Exception as error:
                print(f"    ERROR XGBoost: {error}")

                results["XGBoost"] = {
                    "threshold": 0,
                    "precision": 0,
                    "recall": 0,
                    "f1": 0,
                    "roc_auc": 0,
                    "pr_auc": 0,
                    "mcc": 0,
                    "train_time": 0,
                }

            gc.collect()

            old_df = save_results(csv_path, results, old_df)

    df = old_df if old_df is not None else save_results(csv_path, results, old_df)

    print(f"\n{df.to_string()}")

    del data
    gc.collect()

    if "cuda" in str(device):
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--noise", type=str, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--mamba", action="store_true", help="Train only Mamba")

    args = parser.parse_args()

    run_one(args.noise, args.alpha, args.horizon, args.gpu, args.mamba)