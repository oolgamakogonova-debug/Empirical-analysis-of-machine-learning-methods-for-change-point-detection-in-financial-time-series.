import os
import glob
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("plots", exist_ok=True)

files = sorted(glob.glob("results_stage_b_array/result_*.csv"))
if not files:
    raise RuntimeError("Нет файлов result_*.csv в results_stage_b_array")

df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df.sort_values(["noise", "horizon", "relaxation"]).reset_index(drop=True)
df.to_csv("results_stage_b_array/stage_b_final_merged.csv", index=False)

try:
    import seaborn as sns
    has_seaborn = True
except ImportError:
    has_seaborn = False

noises = ["white", "pink", "red", "blue", "black"]

for noise in noises:
    sub = df[df["noise"] == noise].copy()
    if sub.empty:
        continue

    for metric, cmap, suffix in [
        ("roc_auc", "YlOrRd", "auc"),
        ("f1", "YlGnBu", "f1"),
    ]:
        pivot = sub.pivot(index="horizon", columns="relaxation", values=metric)
        plt.figure(figsize=(10, 8))

        if has_seaborn:
            sns.heatmap(
                pivot,
                annot=True,
                fmt=".3f",
                cmap=cmap,
                cbar_kws={"label": metric}
            )
        else:
            arr = pivot.values
            plt.imshow(arr, aspect="auto", cmap=cmap, origin="upper")
            plt.colorbar(label=metric)
            plt.xticks(range(len(pivot.columns)), pivot.columns)
            plt.yticks(range(len(pivot.index)), pivot.index)
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    plt.text(j, i, f"{arr[i, j]:.3f}", ha="center", va="center", fontsize=9)

        plt.title(f"{metric.upper()}: horizon vs relaxation | noise={noise}")
        plt.xlabel("relaxation")
        plt.ylabel("horizon")
        plt.tight_layout()
        plt.savefig(f"plots/heatmap_{noise}_{suffix}.png", dpi=300)
        plt.close()

print("Saved merged CSV and heatmaps.")