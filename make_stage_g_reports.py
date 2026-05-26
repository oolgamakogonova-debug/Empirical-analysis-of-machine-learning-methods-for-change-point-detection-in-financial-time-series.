from pathlib import Path

import pandas as pd


BASE = Path("results_stage_g_v2_array")
OUT_DIR = BASE / "reports"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_txt(path: Path, title: str, body: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(title + "\n")
        f.write("=" * len(title) + "\n\n")
        f.write(body.strip() + "\n")


def df_txt(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "[empty]"
    return df.to_string(index=False)


v2_path = BASE / "stage_g_v2_final_merged.csv"
compare_path = BASE / "stage_g_v1_vs_v2_comparison_sorted.csv"
regimes_path = BASE / "regimes_classified.csv"
A_path = BASE / "top3_A_normal.csv"
B_path = BASE / "top3_B_heavy_tail.csv"
C_path = BASE / "top3_C_intermediate.csv"

v2 = pd.read_csv(v2_path) if v2_path.exists() else None
compare = pd.read_csv(compare_path) if compare_path.exists() else None
regimes = pd.read_csv(regimes_path) if regimes_path.exists() else None
A = pd.read_csv(A_path) if A_path.exists() else None
B = pd.read_csv(B_path) if B_path.exists() else None
C = pd.read_csv(C_path) if C_path.exists() else None


body1 = []

if v2 is not None:
    valid = v2[
        v2["best_dist"].notna()
        & (v2["best_dist"] != "too_few")
        & (v2["best_dist"] != "none")
    ].copy()

    body1.append(f"Total number of configurations: {len(v2)}")
    body1.append(f"Number of valid configurations: {len(valid)}")

    if len(valid) > 0:
        good = valid[valid["best_ks_pvalue"] > 0.05]
        body1.append(
            f"Configurations where the best fit passes the KS test (p > 0.05): {len(good)}"
        )
        body1.append("")

        dist_counts = valid["best_dist"].value_counts().reset_index()
        dist_counts.columns = ["best_dist", "count"]

        body1.append("AIC winner frequency")
        body1.append("-" * 30)
        body1.append(df_txt(dist_counts))
        body1.append("")

        top10 = valid.sort_values("best_ks_pvalue", ascending=False)[
            [
                "noise",
                "alpha",
                "dt",
                "n_transitions",
                "best_dist",
                "best_ks_pvalue",
                "best_aic",
            ]
        ].head(10)

        body1.append("Top 10 configurations by best_ks_pvalue")
        body1.append("-" * 40)
        body1.append(df_txt(top10))
else:
    body1.append("File stage_g_v2_final_merged.csv was not found.")

write_txt(OUT_DIR / "01_v2_summary.txt", "01 V2 Summary", "\n".join(body1))


body2 = []

if compare is not None:
    body2.append(f"Total number of comparison rows: {len(compare)}")
    body2.append("")

    cols = [
        "noise",
        "alpha",
        "dt",
        "n_transitions_v1",
        "best_dist_v1",
        "best_ks_pvalue_v1",
        "n_transitions_v2",
        "best_dist_v2",
        "best_ks_pvalue_v2",
        "delta_n_transitions",
        "delta_ks_pvalue",
    ]

    body2.append("Top 15 improvements by delta_ks_pvalue")
    body2.append("-" * 40)
    body2.append(df_txt(compare[cols].head(15)))
else:
    body2.append("File stage_g_v1_vs_v2_comparison_sorted.csv was not found.")

write_txt(OUT_DIR / "02_v1_vs_v2.txt", "02 V1 vs V2", "\n".join(body2))


body3 = []

if regimes is not None:
    regime_counts = regimes["regime"].value_counts().reset_index()
    regime_counts.columns = ["regime", "count"]

    ctab = pd.crosstab(regimes["noise"], regimes["regime"]).reset_index()

    body3.append("Distribution by regime")
    body3.append("-" * 30)
    body3.append(df_txt(regime_counts))
    body3.append("")

    body3.append("Distribution by noise type and regime")
    body3.append("-" * 40)
    body3.append(df_txt(ctab))
else:
    body3.append("File regimes_classified.csv was not found.")

write_txt(
    OUT_DIR / "03_regime_classification.txt",
    "03 Regime Classification",
    "\n".join(body3),
)


body4 = []

body4.append("Group A — normal regime")
body4.append("-" * 30)

if A is not None:
    body4.append(
        df_txt(
            A[
                [
                    "noise",
                    "alpha",
                    "dt",
                    "best_dist",
                    "best_ks_pvalue",
                    "best_aic",
                    "n_transitions",
                ]
            ]
        )
    )
else:
    body4.append("File top3_A_normal.csv was not found.")

body4.append("")
body4.append("Group B — heavy-tail regime")
body4.append("-" * 30)

if B is not None:
    body4.append(
        df_txt(
            B[
                [
                    "noise",
                    "alpha",
                    "dt",
                    "best_dist",
                    "best_ks_pvalue",
                    "best_aic",
                    "n_transitions",
                ]
            ]
        )
    )
else:
    body4.append("File top3_B_heavy_tail.csv was not found.")

body4.append("")
body4.append("Group C — intermediate regime")
body4.append("-" * 35)

if C is not None:
    body4.append(
        df_txt(
            C[
                [
                    "noise",
                    "alpha",
                    "dt",
                    "best_dist",
                    "best_ks_pvalue",
                    "best_aic",
                    "n_transitions",
                ]
            ]
        )
    )
else:
    body4.append("File top3_C_intermediate.csv was not found.")

write_txt(
    OUT_DIR / "04_top_configs_by_group.txt",
    "04 Top Configurations by Group",
    "\n".join(body4),
)


body5 = []

body5.append("Main 3x3 figure selection logic")
body5.append("-" * 35)
body5.append("Row A: 3 configurations from A_normal")
body5.append("Row B: 2 strict heavy-tail cases and 1 pseudo-heavy-tail case if needed")
body5.append("Row C: 3 configurations from C_intermediate")
body5.append("")

if A is not None:
    body5.append("Candidates for row A")
    body5.append("-" * 25)
    body5.append(
        df_txt(
            A[
                [
                    "noise",
                    "alpha",
                    "dt",
                    "best_dist",
                    "best_ks_pvalue",
                    "n_transitions",
                ]
            ]
        )
    )
    body5.append("")

if B is not None:
    body5.append("Candidates for row B")
    body5.append("-" * 25)
    body5.append(
        df_txt(
            B[
                [
                    "noise",
                    "alpha",
                    "dt",
                    "best_dist",
                    "best_ks_pvalue",
                    "n_transitions",
                ]
            ]
        )
    )
    body5.append("")

if C is not None:
    body5.append("Candidates for row C")
    body5.append("-" * 25)
    body5.append(
        df_txt(
            C[
                [
                    "noise",
                    "alpha",
                    "dt",
                    "best_dist",
                    "best_ks_pvalue",
                    "n_transitions",
                ]
            ]
        )
    )

write_txt(
    OUT_DIR / "05_main_figure_selection.txt",
    "05 Main Figure Selection",
    "\n".join(body5),
)


body6 = """
The hysteresis detector improved the quality of the inter-transition interval statistics.

In most valid configurations, an intermediate regime is observed, showing
lognormal-like behavior. In contrast, the normal or Kramers-like regime appears
more often for white and blue noise, while strict heavy-tail cases are rare but
still present for red and black noise.

For further visualization, it is reasonable to use:
- 3 representative cases from A_normal,
- 2 strict heavy-tail cases and 1 pseudo-heavy-tail case for B,
- 3 representative cases from C_intermediate.
"""

write_txt(OUT_DIR / "06_final_conclusions.txt", "06 Final Conclusions", body6)

print("DONE")
print(f"Saved folder: {OUT_DIR}")

for p in sorted(OUT_DIR.glob("*.txt")):
    print(p.name)