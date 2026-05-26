import glob
import os

import pandas as pd


INPUT_DIR = "results_stage_c_array"
OUT_CSV = "STAGE_C_ALL_RESULTS.csv"
OUT_XLSX = "STAGE_C_ALL_RESULTS.xlsx"

os.makedirs(INPUT_DIR, exist_ok=True)

files = sorted(glob.glob(os.path.join(INPUT_DIR, "result_*.csv")))

if not files:
    raise RuntimeError(f"No result_*.csv files were found in {INPUT_DIR}")

frames = []

for file_path in files:
    try:
        df = pd.read_csv(file_path)

        if df.empty:
            print(f"Skipping empty file: {file_path}")
            continue

        df["source_file"] = os.path.basename(file_path)
        frames.append(df)

    except Exception as error:
        print(f"Skipping {file_path}: {error}")

if not frames:
    raise RuntimeError("No valid files were found for merging.")

big_df = pd.concat(frames, ignore_index=True)

sort_columns = [
    column
    for column in ["noise", "alpha", "dt", "task_id"]
    if column in big_df.columns
]

if sort_columns:
    big_df = big_df.sort_values(sort_columns).reset_index(drop=True)

big_df.to_csv(OUT_CSV, index=False)

try:
    big_df.to_excel(OUT_XLSX, index=False)
except Exception as error:
    print(f"Excel export failed: {error}")

print("DONE")
print(f"Saved: {OUT_CSV}")
print(f"Saved: {OUT_XLSX}")
print(f"Rows: {len(big_df)}")
print(f"Merged files: {len(frames)}")