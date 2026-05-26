import os
import glob
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("plots", exist_ok=True)
os.makedirs("results_stage_c_array", exist_ok=True)

files = sorted(glob.glob("results_stage_c_array/result_*.csv"))
if not files:
    raise RuntimeError("Нет result_*.csv в results_stage_c_array")

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df.sort_values(["noise", "alpha", "dt"]).reset_index(drop=True)
df.to_csv("results_stage_c_array/stage_c_final_merged.csv", index=False)

try:
    import seaborn as sns
    has_sns = True
except ImportError:
    has_sns = False

for noise in ["white", "pink", "red", "blue", "black"]:
    sub = df[df["noise"] == noise].copy()
    if sub.empty:
        continue

    for metric, vmin, vmax, suffix, cmap in [
        ("roc_auc", 0.5, 1.0, "auc", "YlOrRd"),
        ("f1", 0.0, 1.0, "f1", "YlGnBu"),
    ]:
        pivot = sub.pivot(index="alpha", columns="dt", values=metric)
        plt.figure(figsize=(12, 8))

        if has_sns:
            sns.heatmap(
                pivot,
                annot=True,
                fmt=".3f",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                cbar_kws={"label": metric},
            )
        else:
            arr = pivot.values
            plt.imshow(arr, aspect="auto", cmap=cmap, origin="upper", vmin=vmin, vmax=vmax)
            plt.colorbar(label=metric)
            plt.xticks(range(len(pivot.columns)), pivot.columns)
            plt.yticks(range(len(pivot.index)), pivot.index)
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    plt.text(j, i, f"{arr[i, j]:.3f}", ha="center", va="center", fontsize=8)

        plt.title(f"{metric.upper()}: alpha x dt | noise={noise}")
        plt.xlabel("dt")
        plt.ylabel("alpha")
        plt.tight_layout()
        plt.savefig(f"plots/grid_{noise}_{suffix}.png", dpi=300)
        plt.close()

print("Saved merged CSV and heatmaps.")