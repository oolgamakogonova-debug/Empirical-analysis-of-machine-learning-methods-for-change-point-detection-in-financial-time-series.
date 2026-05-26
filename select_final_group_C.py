import pandas as pd


INPUT_PATH = "results_stage_g_v2_array/stage_g_v2_final_merged.csv"
OUTPUT_CSV = "results_stage_g_v2_array/final_group_C_colored.csv"
OUTPUT_TXT = "results_stage_g_v2_array/final_group_C_colored.txt"

COLUMNS = [
    "noise",
    "alpha",
    "dt",
    "best_dist",
    "best_ks_pvalue",
    "n_transitions",
]

df = pd.read_csv(INPUT_PATH)

winners = df[
    df["best_dist"].notna()
    & (df["best_dist"] != "too_few")
    & (df["best_dist"] != "none")
].copy()

print("=== BEST LOGNORMAL CONFIGURATIONS FOR COLORED NOISES ===")

final_group_c = []

for noise in ["pink", "red", "black"]:
    print(f"\n=== {noise} ===")

    subset = winners[
        (winners["noise"] == noise)
        & (winners["best_dist"] == "lognorm")
    ].sort_values(
        ["best_ks_pvalue", "n_transitions"],
        ascending=[False, False],
    )

    print(subset[COLUMNS].head(5).to_string(index=False))

    best_one = subset.head(1)

    if not best_one.empty:
        final_group_c.append(best_one)

if final_group_c:
    final_group_c = pd.concat(final_group_c, ignore_index=True)
    final_group_c.to_csv(OUTPUT_CSV, index=False)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as file:
        file.write(final_group_c[COLUMNS].to_string(index=False))

    print("\n=== FINAL GROUP C ===")
    print(final_group_c[COLUMNS].to_string(index=False))

    print("\nSaved:")
    print(OUTPUT_CSV)
    print(OUTPUT_TXT)

else:
    print("\nNo valid colored lognormal configurations were found.")