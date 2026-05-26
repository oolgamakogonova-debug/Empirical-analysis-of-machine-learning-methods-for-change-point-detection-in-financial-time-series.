import glob
import os

import numpy as np
import pandas as pd


def make_summary():
    files = sorted(glob.glob("results/*.csv"))

    if not files:
        print("No results found.")
        return

    all_dfs = []

    for file_path in files:
        if "ALL_RESULTS" in file_path or "summary" in file_path.lower():
            continue

        try:
            df = pd.read_csv(file_path, index_col=0)
        except Exception:
            continue

        base = os.path.basename(file_path).replace(".csv", "")
        parts = base.split("_")

        try:
            noise = parts[0]
            alpha = float(parts[1][1:])
            horizon = int(parts[2][1:])
        except Exception:
            continue

        df["noise"] = noise
        df["alpha"] = alpha
        df["horizon"] = horizon
        df["model"] = df.index

        all_dfs.append(df)

    if not all_dfs:
        print("No data to summarize.")
        return

    big = pd.concat(all_dfs, ignore_index=True)

    if "error" in big.columns:
        big = big[big["error"].isna() | (big["error"] == "")]

    big.to_csv("results/ALL_RESULTS.csv", index=False)

    print(f"\n{'=' * 60}")
    print(f"  Summary saved to results/ALL_RESULTS.csv ({len(big)} rows)")
    print(f"{'=' * 60}")

    metric_columns = ["roc_auc", "f1", "pr_auc", "mcc", "train_time"]
    existing_columns = [column for column in metric_columns if column in big.columns]

    if existing_columns:
        print("\n=== AVERAGE METRICS BY MODEL ===")
        avg = (
            big.groupby("model")[existing_columns]
            .mean()
            .sort_values("roc_auc", ascending=False)
        )
        print(avg.round(4).to_string())

    if "roc_auc" in big.columns:
        print("\n=== ROC-AUC BY NOISE TYPE ===")
        pivot = big.pivot_table(
            values="roc_auc",
            index="model",
            columns="noise",
            aggfunc="mean",
        )
        print(pivot.round(4).to_string())

        print("\n=== ROC-AUC BY HORIZON ===")
        pivot = big.pivot_table(
            values="roc_auc",
            index="model",
            columns="horizon",
            aggfunc="mean",
        )
        print(pivot.round(4).to_string())

        print("\n=== ROC-AUC BY ALPHA ===")
        pivot = big.pivot_table(
            values="roc_auc",
            index="model",
            columns="alpha",
            aggfunc="mean",
        )
        print(pivot.round(4).to_string())

    total_configs = 60
    all_models = {
        "LSTM",
        "GRU",
        "Transformer",
        "TFT",
        "PatchTST",
        "XGBoost",
        "Mamba",
    }

    n_complete = 0
    n_partial = 0

    for file_path in files:
        if "ALL_RESULTS" in file_path:
            continue

        try:
            df = pd.read_csv(file_path, index_col=0)
            have = set(df.index) & all_models

            if have == all_models:
                n_complete += 1
            elif len(have) > 0:
                n_partial += 1

        except Exception:
            pass

    print("\n=== PROGRESS ===")
    print(f"  Complete configurations: {n_complete}/{total_configs}")
    print(f"  Partial configurations:  {n_partial}/{total_configs}")
    print(f"  Not started:             {total_configs - n_complete - n_partial}/{total_configs}")

    if "roc_auc" in big.columns:
        avg_auc = big.groupby("model")["roc_auc"].mean()
        best_model = avg_auc.idxmax()
        best_auc = avg_auc.max()

        print(f"\n  Best model: {best_model} (average ROC-AUC = {best_auc:.4f})")


if __name__ == "__main__":
    make_summary()