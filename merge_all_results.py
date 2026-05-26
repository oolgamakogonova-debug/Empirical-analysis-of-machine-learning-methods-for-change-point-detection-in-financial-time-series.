import glob
import os
import re

import pandas as pd


RESULTS_DIR = "results"
OUTPUT_CSV = "ALL_RESULTS.csv"
OUTPUT_XLSX = "ALL_RESULTS.xlsx"


def parse_name(filename: str):
    base = os.path.basename(filename).replace(".csv", "")
    match = re.match(r"^(.*?)_a([0-9.]+)_h([0-9]+)$", base)

    if match is None:
        raise ValueError(f"Bad filename format: {filename}")

    noise = match.group(1)
    alpha = float(match.group(2))
    horizon = int(match.group(3))

    return noise, alpha, horizon


all_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.csv")))

all_files = [
    file_path
    for file_path in all_files
    if os.path.basename(file_path) not in {OUTPUT_CSV, OUTPUT_XLSX}
]

frames = []

for file_path in all_files:
    try:
        noise, alpha, horizon = parse_name(file_path)

        df = pd.read_csv(file_path, index_col=0)

        if df.empty:
            print(f"Skipping empty file: {file_path}")
            continue

        df = df.reset_index().rename(columns={"index": "model"})
        df["noise"] = noise
        df["alpha"] = alpha
        df["horizon"] = horizon
        df["source_file"] = os.path.basename(file_path)

        frames.append(df)

    except Exception as error:
        print(f"Skipping {file_path}: {error}")

if not frames:
    raise RuntimeError("No valid result files were found.")

big_df = pd.concat(frames, ignore_index=True)

front_columns = ["noise", "alpha", "horizon", "model", "source_file"]
other_columns = [col for col in big_df.columns if col not in front_columns]
big_df = big_df[front_columns + other_columns]

big_df = big_df.sort_values(
    by=["noise", "alpha", "horizon", "model"]
).reset_index(drop=True)

big_df.to_csv(OUTPUT_CSV, index=False)

try:
    big_df.to_excel(OUTPUT_XLSX, index=False)
except Exception as error:
    print(f"Excel export failed: {error}")

print("DONE")
print(f"Saved: {OUTPUT_CSV}")
print(f"Saved: {OUTPUT_XLSX}")
print(f"Rows: {len(big_df)}")
print(f"Merged files: {len(frames)}")