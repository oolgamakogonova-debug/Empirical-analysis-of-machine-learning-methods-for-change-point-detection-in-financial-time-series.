import os
import gc
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats
import colorednoise as cn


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
}

T_TOTAL = 5000.0
MIN_PLATEAU = 10
MAX_STEPS = 5_000_000

PLOTS_DIR = "plots_stage_g"
RESULTS_DIR = "results_stage_g_array"

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def get_combo(task_id: int):
    combos = [
        (noise, alpha, dt)
        for noise in NOISES
        for alpha in ALPHAS
        for dt in DTS
    ]

    if task_id < 0 or task_id >= len(combos):
        raise ValueError(f"task_id={task_id} is outside the valid range 0..{len(combos) - 1}")

    return combos[task_id]


def generate_long_series(alpha, noise_type, dt, total_time, seed=SEED):
    beta_map = {
        "white": 0,
        "pink": 1,
        "red": 2,
        "blue": -1,
        "black": 3,
    }

    n_steps = int(total_time / dt)
    n_steps = min(n_steps, MAX_STEPS)

    rng = np.random.default_rng(seed)
    sqrt_dt = np.sqrt(dt)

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


def get_intertransition_intervals(x, min_plateau=10):
    k = np.round((x / np.pi - 1.0) / 2.0).astype(int)
    raw_change_points = np.where(np.diff(k) != 0)[0] + 1

    change_points = []
    previous_cp = 0

    for cp in raw_change_points:
        if cp - previous_cp >= min_plateau:
            change_points.append(cp)
            previous_cp = cp

    change_points = np.array(change_points)

    if len(change_points) < 2:
        return np.array([])

    return np.diff(change_points)


def fit_and_test(intervals):
    if len(intervals) < 30:
        return None

    results = {}
    data = intervals.astype(np.float64)

    for name, distribution in DISTRIBUTIONS.items():
        try:
            params = distribution.fit(data)
            ks_stat, ks_pvalue = stats.kstest(data, distribution.cdf, args=params)

            log_likelihood = np.sum(distribution.logpdf(data, *params))
            n_params = len(params)
            aic = 2 * n_params - 2 * log_likelihood

            results[name] = {
                "params": params,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_pvalue,
                "aic": aic,
                "log_likelihood": log_likelihood,
            }

        except Exception:
            results[name] = {
                "params": None,
                "ks_stat": np.nan,
                "ks_pvalue": np.nan,
                "aic": np.inf,
                "log_likelihood": -np.inf,
            }

    return results


def plot_histogram_with_fits(intervals, fit_results, title, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    valid_fits = [
        (name, result)
        for name, result in fit_results.items()
        if result["params"] is not None
    ]

    best_fits = sorted(valid_fits, key=lambda x: x[1]["aic"])[:3]

    x_range = np.linspace(intervals.min(), intervals.max(), 500)
    colors = ["red", "green", "orange"]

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

    for (name, result), color in zip(best_fits, colors):
        try:
            pdf = DISTRIBUTIONS[name].pdf(x_range, *result["params"])
            ax.plot(
                x_range,
                pdf,
                color=color,
                linewidth=2,
                label=f"{name} (KS p={result['ks_pvalue']:.3f}, AIC={result['aic']:.0f})",
            )
        except Exception:
            pass

    ax.set_xlabel("Interval between transitions (steps)")
    ax.set_ylabel("Density")
    ax.set_title(f"{title}\nLinear scale")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]

    counts, bin_edges = np.histogram(intervals, bins=50, density=True)
    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    positive_counts = counts > 0

    ax.loglog(
        bin_centers[positive_counts],
        counts[positive_counts],
        "o",
        color="steelblue",
        markersize=5,
        label="Data",
    )

    for (name, result), color in zip(best_fits, colors):
        try:
            pdf = DISTRIBUTIONS[name].pdf(x_range, *result["params"])
            positive_pdf = pdf > 0

            ax.loglog(
                x_range[positive_pdf],
                pdf[positive_pdf],
                color=color,
                linewidth=2,
                label=name,
            )
        except Exception:
            pass

    ax.set_xlabel("Interval (steps), log")
    ax.set_ylabel("Density, log")
    ax.set_title("Log-log scale")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def add_empty_statistics(row):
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


def add_interval_statistics(row, intervals):
    row["mean_interval"] = float(np.mean(intervals))
    row["median_interval"] = float(np.median(intervals))
    row["std_interval"] = float(np.std(intervals))
    row["min_interval"] = int(np.min(intervals))
    row["max_interval"] = int(np.max(intervals))


def add_distribution_results(row, fit_results):
    for dist_name in DISTRIBUTIONS:
        result = fit_results.get(dist_name)

        if result is not None and result["params"] is not None:
            row[f"{dist_name}_ks_pvalue"] = result["ks_pvalue"]
            row[f"{dist_name}_aic"] = result["aic"]
        else:
            row[f"{dist_name}_ks_pvalue"] = np.nan
            row[f"{dist_name}_aic"] = np.nan


def add_best_fit(row, fit_results):
    valid_results = {
        name: result
        for name, result in fit_results.items()
        if result["params"] is not None and np.isfinite(result["aic"])
    }

    if not valid_results:
        row["best_dist"] = "none"
        row["best_aic"] = np.nan
        row["best_ks_pvalue"] = np.nan
        row["status"] = "no_valid_fit"
        return None

    best_name = min(valid_results.keys(), key=lambda name: valid_results[name]["aic"])

    row["best_dist"] = best_name
    row["best_aic"] = valid_results[best_name]["aic"]
    row["best_ks_pvalue"] = valid_results[best_name]["ks_pvalue"]
    row["status"] = "ok"

    return best_name


def main():
    task_id_str = os.environ.get("SLURM_ARRAY_TASK_ID")

    if task_id_str is None:
        raise RuntimeError("SLURM_ARRAY_TASK_ID is not set")

    task_id = int(task_id_str)
    noise, alpha, dt = get_combo(task_id)

    print(f"Task {task_id}: noise={noise}, alpha={alpha}, dt={dt}", flush=True)

    start_time = time.time()

    row = {
        "task_id": task_id,
        "noise": noise,
        "alpha": alpha,
        "dt": dt,
        "T_total": T_TOTAL,
    }

    try:
        x = generate_long_series(alpha, noise, dt, T_TOTAL)

        row["n_steps"] = len(x)
        print(f"Generated series: n_steps={len(x)}", flush=True)

        intervals = get_intertransition_intervals(x, min_plateau=MIN_PLATEAU)

        row["n_transitions"] = int(len(intervals))
        print(f"Transitions found: {len(intervals)}", flush=True)

        if len(intervals) < 30:
            add_empty_statistics(row)

        else:
            add_interval_statistics(row, intervals)

            fit_results = fit_and_test(intervals)
            add_distribution_results(row, fit_results)

            best_name = add_best_fit(row, fit_results)

            if best_name is not None:
                print(f"Best fit: {best_name}", flush=True)

            title = f"noise={noise}, alpha={alpha}, dt={dt}"
            save_path = os.path.join(PLOTS_DIR, f"hist_{noise}_a{alpha}_dt{dt}.png")

            plot_histogram_with_fits(intervals, fit_results, title, save_path)

            print(f"Saved plot: {save_path}", flush=True)

        row["elapsed_sec"] = round(time.time() - start_time, 2)

    except Exception as error:
        row["status"] = f"error: {error}"
        row["elapsed_sec"] = round(time.time() - start_time, 2)

        print(f"ERROR: {error}", flush=True)

    output_path = os.path.join(
        RESULTS_DIR,
        f"result_{task_id:03d}_{noise}_a{alpha}_dt{dt}.csv",
    )

    pd.DataFrame([row]).to_csv(output_path, index=False)

    print(f"Saved row: {output_path}", flush=True)

    gc.collect()


if __name__ == "__main__":
    main()