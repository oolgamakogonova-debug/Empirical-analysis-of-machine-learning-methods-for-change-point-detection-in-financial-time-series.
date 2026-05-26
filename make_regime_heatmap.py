import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

BASE = "results_stage_g_v2_array"
INPUT_CSV = os.path.join(BASE, "regimes_classified.csv")
OUT_PATH = os.path.join(BASE, "regime_heatmap.png")

df = pd.read_csv(INPUT_CSV)

regime_to_int = {
    "A_normal": 0,
    "B_heavy_tail": 1,
    "C_intermediate": 2,
    "other": 3
}
df["regime_int"] = df["regime"].map(regime_to_int)

cmap = ListedColormap(["#2ecc71", "#e74c3c", "#3498db", "#95a5a6"])

legend_patches = [
    Patch(color="#2ecc71", label="A — Normal"),
    Patch(color="#e74c3c", label="B — Heavy-tail"),
    Patch(color="#3498db", label="C — Intermediate"),
    Patch(color="#95a5a6", label="Other"),
]

short_names = {
    "weibull_min": "wbl",
    "lognorm": "lgn",
    "expon": "exp",
    "gamma": "gam",
    "student_t": "stu",
    "cauchy": "cau",
    "pareto": "par",
    "genpareto": "gpd",
    "norm": "nrm"
}

noises = ["white", "pink", "red", "blue", "black"]
fig, axes = plt.subplots(1, 5, figsize=(22, 5), sharey=True)

for ax, noise in zip(axes, noises):
    sub = df[df["noise"] == noise].copy()

    if sub.empty:
        ax.set_title(f"{noise} (no data)")
        ax.axis("off")
        continue

    pivot_regime = sub.pivot(index="alpha", columns="dt", values="regime_int")
    pivot_dist = sub.pivot(index="alpha", columns="dt", values="best_dist")

    pivot_regime = pivot_regime.sort_index().sort_index(axis=1)
    pivot_dist = pivot_dist.sort_index().sort_index(axis=1)

    ax.imshow(pivot_regime.values, cmap=cmap, vmin=0, vmax=3, aspect="auto")

    ax.set_xticks(range(len(pivot_regime.columns)))
    ax.set_xticklabels([str(x) for x in pivot_regime.columns], rotation=45)
    ax.set_yticks(range(len(pivot_regime.index)))
    ax.set_yticklabels([str(x) for x in pivot_regime.index])

    ax.set_xlabel("dt")
    if noise == "white":
        ax.set_ylabel("alpha")

    ax.set_title(f"{noise} noise")

    for i, alpha in enumerate(pivot_regime.index):
        for j, dt in enumerate(pivot_regime.columns):
            dist = pivot_dist.loc[alpha, dt]
            if pd.notna(dist):
                label = short_names.get(dist, dist[:3])
                ax.text(j, i, label, ha="center", va="center", fontsize=8, color="white", fontweight="bold")

fig.legend(handles=legend_patches, loc="lower center", ncol=4, fontsize=11, bbox_to_anchor=(0.5, -0.05))
plt.suptitle("Phase diagram of inter-transition statistics across noise colors", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"Saved: {OUT_PATH}")