import pandas as pd


INPUT_PATH = "results_stage_g_v2_array/stage_g_v2_final_merged.csv"
OUTPUT_FULL_PATH = "results_stage_g_v2_array/regimes_classified.csv"
OUTPUT_COMPACT_PATH = "results_stage_g_v2_array/regimes_classified_compact.csv"


df = pd.read_csv(INPUT_PATH)

winners = df[
    df["best_dist"].notna()
    & (df["best_dist"] != "too_few")
    & (df["best_dist"] != "none")
].copy()


def classify(row):
    dist = row["best_dist"]

    if dist in ["expon", "gamma", "weibull_min", "norm"]:
        return "A_normal"
    if dist == "lognorm":
        return "C_intermediate"
    if dist in ["pareto", "genpareto", "cauchy", "student_t"]:
        return "B_heavy_tail"

    return "other"


winners["regime"] = winners.apply(classify, axis=1)

winners.to_csv(OUTPUT_FULL_PATH, index=False)

final_cols = [
    "noise",
    "alpha",
    "dt",
    "n_transitions",
    "best_dist",
    "best_ks_pvalue",
    "best_aic",
    "regime",
    "status",
]

winners[final_cols].to_csv(OUTPUT_COMPACT_PATH, index=False)

print("DONE")
print(f"Saved: {OUTPUT_FULL_PATH}")
print(f"Saved: {OUTPUT_COMPACT_PATH}")

print("\n=== Regime distribution ===")
print(winners["regime"].value_counts())

print("\n=== Distribution by noise type and regime ===")
print(pd.crosstab(winners["noise"], winners["regime"]))