import glob
import os

import pandas as pd


OUTPUT_DIR = "results_stage_g_array"
OUTPUT_CSV = f"{OUTPUT_DIR}/stage_g_final_merged.csv"
OUTPUT_XLSX = f"{OUTPUT_DIR}/stage_g_final_merged.xlsx"

os.makedirs(OUTPUT_DIR, exist_ok=True)

files = sorted(glob.glob(f"{OUTPUT_DIR}/result_*.csv"))

if not files:
    raise RuntimeError(f"No result_*.csv files were found in {OUTPUT_DIR}")

df = pd.concat(
    [pd.read_csv(file_path) for file_path in files],
    ignore_index=True,
)

df = df.sort_values(["noise", "alpha", "dt"]).reset_index(drop=True)

df.to_csv(OUTPUT_CSV, index=False)
df.to_excel(OUTPUT_XLSX, index=False)

print("DONE")
print(f"Saved: {OUTPUT_CSV}")
print(f"Saved: {OUTPUT_XLSX}")
print(f"Rows: {len(df)}")

valid_df = df[
    df["best_dist"].notna()
    & (df["best_dist"] != "too_few")
    & (df["best_dist"] != "none")
]

if len(valid_df) > 0:
    distribution_counts = (
        valid_df.groupby(["noise", "best_dist"])
        .size()
        .unstack(fill_value=0)
    )

    print("\nBest distribution counts by noise:")
    print(distribution_counts.to_string())