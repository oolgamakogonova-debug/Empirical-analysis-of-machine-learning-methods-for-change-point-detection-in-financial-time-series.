import pandas as pd


INPUT_PATH = "results_stage_g_v2_array/stage_g_v2_final_merged.csv"

COLUMNS = [
    "noise",
    "alpha",
    "dt",
    "n_transitions",
    "best_dist",
    "best_ks_pvalue",
    "best_aic",
]

df = pd.read_csv(INPUT_PATH)

print("=== OVERALL STATISTICS FOR 100 CELLS ===")
print(f"Total configurations: {len(df)}")

valid = df[
    df["best_dist"].notna()
    & (df["best_dist"] != "too_few")
    & (df["best_dist"] != "none")
].copy()

print(f"Valid configurations: {len(valid)}")

good = valid[valid["best_ks_pvalue"] > 0.05]
print(f"Cells where the best fit passes the KS test (p > 0.05): {len(good)}")

print("\n=== AIC WINNERS ===")
print(valid["best_dist"].value_counts())

print("\n=== BY NOISE TYPE ===")

for noise in ["white", "pink", "red", "blue", "black"]:
    subset = valid[valid["noise"] == noise]
    print(f"\n{noise}: {subset['best_dist'].value_counts().to_dict()}")

print("\n=== TOP 10 BY best_ks_pvalue ===")
print(
    valid.sort_values("best_ks_pvalue", ascending=False)[COLUMNS]
    .head(10)
    .to_string(index=False)
)