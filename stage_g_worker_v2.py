import gc
import os
import time
import warnings

import colorednoise as cn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

NOISES = ["white", "pink", "red", "blue", "black"]
ALPHAS = [0.5, 1.0, 2.0, 3.0, 5.0]
DTS = [0.001, 0.01, 0.05, 0.1]

DISTRIBUTIONS = {
    "expon": stats.expon,
    "norm": stats.norm,
    "student_t": stats.t,
    "cauchy": stats.cauchy,
    "weibull_min": stats.weibull_min,
    "lognorm": stats.lognorm,
    "gamma": stats.gamma,
    "pareto": stats.pareto,
    "genpareto": stats.genpareto,
}

T_TOTAL = 5000.0
WELL_RADIUS = 0.4 * np.pi

os.makedirs("plots_stage_g_v2", exist_ok=True)
os.makedirs("results_stage_g_v2_array", exist_ok=True)


def get_combo(task_id: int):
    combos = []

    for noise in NOISES:
        for alpha in ALPHAS:
            for dt in DTS:
                combos.append((noise, alpha, dt))

    if task_id < 0 or task_id >= len(combos):
        raise ValueError(f"task_id={task_id} is outside the valid range 0..{len(combos) - 1}")

    return combos[task_id]


def generate_long_series(alpha, noise_type, dt, T, seed=SEED):
    beta_map = {
        "white": 0,
        "pink": 1,
        "red": 2,
        "blue": -1,
        "black": 3,
    }

    n_steps = int(T / dt)

    if n_steps > 5_000_000:
        n_steps = 5_000_000

    sqrt_dt = np.sqrt(dt)
    rng = np.random.default_rng(seed)

    x = np.zeros(n_steps, dtype=np.float64)
    x[0] = rng.uniform(-0.5, 0.5)

    noise = cn.powerlaw_psd_gaussian(
        beta_map[noise_type],
        n_steps,
        random_state=np.random.RandomState(seed),
    )

    noise /= np.std(noise) + 1e-12

    for j in range(n_steps - 1):
        x[j + 1] = x[j] + np.sin(x[j]) * dt + alpha * noise[j] * sqrt_dt

    return x


def get_intertransition_intervals(x, well_radius=0.4 * np.pi):
    k_nearest = np.round(x / (2 * np.pi)).astype(int)
    dist_to_well = np.abs(x - k_nearest * 2 * np.pi)
    in_well = dist_to_well < well_radius

    confirmed_well = []
    last_well = None

    for i in range(len(x)):
        if in_well[i]:
            if last_well is None or k_nearest[i] != last_well:
                confirmed_well.append((i, k_nearest[i]))
                last_well = k_nearest[i]

    if len(confirmed_well) < 2:
        return np.array([])

    transition_steps = [
        confirmed_well[i][0]
        for i in range(1, len(confirmed_well))
        if confirmed_well[i][1] != confirmed_well[i - 1][1]
    ]

    if len(transition_steps) < 2:
        return np.array([])

    return np.diff(transition_steps)


def fit_and_test(intervals):
    if len(intervals) < 30:
        return None

    results = {}
    data = intervals.astype(np.float64)

    for name, dist in DISTRIBUTIONS.items():
        try:
            params = dist.fit(data)
            ks_stat, ks_pvalue = stats.kstest(data, dist.cdf, args=params)

            log_lik = np.sum(dist.logpdf(data, *params))
            k_params = len(params)
            aic = 2 * k_params - 2 * log_lik

            results[name] = {
                "params": params,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_pvalue,
                "aic": aic,
                "log_lik": log_lik,
            }

        except Exception:
            results[name] = {
                "params": None,
                "ks_stat": np.nan,
                "ks_pvalue": np.nan,
                "aic": np.inf,
                "log_lik": -np.inf,
            }

    return results


def plot_histogram_with_fits(intervals, fit_results, title, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]

    ax.hist(
        intervals,
        bins=50,
        density=True,
        alpha=0.6,
        color="steelblue",
        edgecolor="black",
        label=f"Data (n={len(intervals)})",
    )

    sorted_fits = sorted(
        [(name, result) for name, result in fit_results.items() if result["params"] is not None],
        key=lambda item: item[1]["aic"],
    )[:3]

    x_range = np.linspace(intervals.min(), intervals.max(), 500)
    colors = ["red", "green", "orange"]

    for (name, result), color in zip(sorted_fits, colors):
        try:
            pdf = DISTRIBUTIONS[name].pdf(x_range, *result["params"])

            ax.plot(
                x_range,
                pdf,
                color,
                lw=2,
                label=f"{name} (KS p={result['ks_pvalue']:.3f}, AIC={result['aic']:.0f})",
            )

        except Exception:
            pass

    ax.set_xlabel("Interval between transitions, steps")
    ax.set_ylabel("Density")
    ax.set_title(f"{title}\nLinear scale")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]

    counts, bin_edges = np.histogram(intervals, bins=50, density=True)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    nonzero = counts > 0

    ax.loglog(
        bin_centers[nonzero],
        counts[nonzero],
        "o",
        color="steelblue",
        markersize=5,
        label="Data",
    )

    for (name, result), color in zip(sorted_fits, colors):
        try:
            pdf = DISTRIBUTIONS[name].pdf(x_range, *result["params"])
            positive_pdf = pdf > 0

            ax.loglog(
                x_range[positive_pdf],
                pdf[positive_pdf],
                color,
                lw=2,
                label=name,
            )

        except Exception:
            pass

    ax.set_xlabel("Interval, steps")
    ax.set_ylabel("Density")
    ax.set_title("Log-log scale")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    task_id_str = os.environ.get("SLURM_ARRAY_TASK_ID")

    if task_id_str is None:
        raise RuntimeError("SLURM_ARRAY_TASK_ID is not set")

    task_id = int(task_id_str)
    noise, alpha, dt = get_combo(task_id)

    print(f"Task {task_id}: noise={noise}, alpha={alpha}, dt={dt}", flush=True)

    t0 = time.time()

    row = {
        "task_id": task_id,
        "noise": noise,
        "alpha": alpha,
        "dt": dt,
        "T_total": T_TOTAL,
        "detector": "hysteresis",
        "well_radius": WELL_RADIUS,
    }

    try:
        x = generate_long_series(alpha, noise, dt, T_TOTAL)

        row["n_steps"] = len(x)
        print(f"Generated series, n_steps={len(x)}", flush=True)

        intervals = get_intertransition_intervals(x, well_radius=WELL_RADIUS)
        n_transitions = len(intervals)

        row["n_transitions"] = int(n_transitions)
        print(f"Transitions found: {n_transitions}", flush=True)

        if n_transitions < 30:
            row.update(
                {
                    "mean_interval": np.nan,
                    "median_interval": np.nan,
                    "std_interval": np.nan,
                    "min_interval": np.nan,
                    "max_interval": np.nan,
                    "best_dist": "too_few",
                    "best_aic": np.nan,
                    "best_ks_pvalue": np.nan,
                    "status": "too_few",
                }
            )

        else:
            row["mean_interval"] = float(np.mean(intervals))
            row["median_interval"] = float(np.median(intervals))
            row["std_interval"] = float(np.std(intervals))
            row["min_interval"] = int(np.min(intervals))
            row["max_interval"] = int(np.max(intervals))

            fit_results = fit_and_test(intervals)

            for dist_name in DISTRIBUTIONS:
                if (
                    fit_results is not None
                    and dist_name in fit_results
                    and fit_results[dist_name]["params"] is not None
                ):
                    row[f"{dist_name}_ks_pvalue"] = fit_results[dist_name]["ks_pvalue"]
                    row[f"{dist_name}_aic"] = fit_results[dist_name]["aic"]
                else:
                    row[f"{dist_name}_ks_pvalue"] = np.nan
                    row[f"{dist_name}_aic"] = np.nan

            valid = {
                name: result
                for name, result in fit_results.items()
                if result["params"] is not None and np.isfinite(result["aic"])
            }

            if valid:
                best_name = min(valid.keys(), key=lambda name: valid[name]["aic"])

                row["best_dist"] = best_name
                row["best_aic"] = valid[best_name]["aic"]
                row["best_ks_pvalue"] = valid[best_name]["ks_pvalue"]
                row["status"] = "ok"

                print(f"Best fit: {best_name}", flush=True)

            else:
                row["best_dist"] = "none"
                row["best_aic"] = np.nan
                row["best_ks_pvalue"] = np.nan
                row["status"] = "no_valid_fit"

            title = f"noise={noise}, alpha={alpha}, dt={dt}"
            save_path = f"plots_stage_g_v2/hist_{noise}_a{alpha}_dt{dt}.png"

            plot_histogram_with_fits(intervals, fit_results, title, save_path)

            print(f"Saved plot: {save_path}", flush=True)

        row["elapsed_sec"] = round(time.time() - t0, 2)

    except Exception as error:
        row["status"] = f"error: {error}"
        row["elapsed_sec"] = round(time.time() - t0, 2)

        print(f"ERROR: {error}", flush=True)

    out_path = f"results_stage_g_v2_array/result_{task_id:03d}_{noise}_a{alpha}_dt{dt}.csv"

    pd.DataFrame([row]).to_csv(out_path, index=False)

    print(f"Saved row: {out_path}", flush=True)

    gc.collect()


if __name__ == "__main__":
    main()