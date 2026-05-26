import pandas as pd


INPUT_PATH = "results_stage_g_v2_array/regimes_classified.csv"

OUTPUT_A = "results_stage_g_v2_array/top3_A_normal.csv"
OUTPUT_B = "results_stage_g_v2_array/top3_B_heavy_tail.csv"
OUTPUT_C = "results_stage_g_v2_array/top3_C_intermediate.csv"
OUTPUT_ALL = "results_stage_g_v2_array/top3_all_regimes.csv"
OUTPUT_SUMMARY = "results_stage_g_v2_array/top3_regimes_summary.txt"

COLUMNS = [
    "noise",
    "alpha",
    "dt",
    "best_dist",
    "best_ks_pvalue",
    "best_aic",
    "n_transitions",
]


winners = pd.read_csv(INPUT_PATH)
winners = winners[winners["n_transitions"] > 100].copy()

A = winners[winners["regime"] == "A_normal"].copy()
A_top3 = A.sort_values(
    ["best_ks_pvalue", "n_transitions"],
    ascending=[False, False],
).head(3)

B = winners[winners["regime"] == "B_heavy_tail"].copy()
B_top3 = B.sort_values(
    ["best_aic", "best_ks_pvalue", "n_transitions"],
    ascending=[True, False, False],
).head(3)

C = winners[winners["regime"] == "C_intermediate"].copy()
C_top3 = C.sort_values(
    ["best_ks_pvalue", "n_transitions"],
    ascending=[False, False],
).head(3)

A_top3.to_csv(OUTPUT_A, index=False)
B_top3.to_csv(OUTPUT_B, index=False)
C_top3.to_csv(OUTPUT_C, index=False)

top_all = pd.concat([A_top3, B_top3, C_top3], ignore_index=True)
top_all.to_csv(OUTPUT_ALL, index=False)

with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as file:
    file.write("=== GROUP A: NORMAL REGIME ===\n")
    file.write(A_top3[COLUMNS].to_string(index=False))
    file.write("\n\n")

    file.write("=== GROUP B: HEAVY-TAIL REGIME ===\n")
    file.write(B_top3[COLUMNS].to_string(index=False))
    file.write("\n\n")

    file.write("=== GROUP C: INTERMEDIATE REGIME ===\n")
    file.write(C_top3[COLUMNS].to_string(index=False))
    file.write("\n")

print("DONE")
print(f"Saved: {OUTPUT_A}")
print(f"Saved: {OUTPUT_B}")
print(f"Saved: {OUTPUT_C}")
print(f"Saved: {OUTPUT_ALL}")
print(f"Saved: {OUTPUT_SUMMARY}")

print("\n=== GROUP A: NORMAL REGIME ===")
print(A_top3[COLUMNS].to_string(index=False))

print("\n=== GROUP B: HEAVY-TAIL REGIME ===")
print(B_top3[COLUMNS].to_string(index=False))

print("\n=== GROUP C: INTERMEDIATE REGIME ===")
print(C_top3[COLUMNS].to_string(index=False))