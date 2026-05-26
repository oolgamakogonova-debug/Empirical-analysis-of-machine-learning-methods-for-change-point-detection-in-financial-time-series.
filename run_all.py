import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from config import ALL_CONFIGS


def run_single(args):
    noise, alpha, horizon, gpu_id, mamba_flag = args

    cmd = [
        sys.executable,
        "run_worker.py",
        "--gpu",
        str(gpu_id),
        "--noise",
        noise,
        "--alpha",
        str(alpha),
        "--horizon",
        str(horizon),
    ]

    if mamba_flag:
        cmd.append("--mamba")

    label = f"[GPU{gpu_id}] {noise} a={alpha} h={horizon}"

    if mamba_flag:
        label += " (Mamba)"

    print(f"  START: {label}")

    t0 = time.time()

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=7200,
        )

        elapsed = time.time() - t0

        if result.returncode == 0:
            print(f"  DONE:  {label} [{elapsed:.0f}s]")
        else:
            print(f"  FAIL:  {label} [{elapsed:.0f}s]")
            print(f"         stderr: {result.stderr[-500:]}")

        return noise, alpha, horizon, result.returncode, elapsed

    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        print(f"  TIMEOUT: {label} [{elapsed:.0f}s]")
        return noise, alpha, horizon, -1, elapsed

    except Exception as error:
        elapsed = time.time() - t0
        print(f"  ERROR: {label}: {error}")
        return noise, alpha, horizon, -2, elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mamba", action="store_true", help="Train only Mamba")
    parser.add_argument("--test", action="store_true", help="Run a quick test on one configuration")
    parser.add_argument("--gpus", type=int, default=8, help="Number of GPUs")
    parser.add_argument("--max-workers", type=int, default=None, help="Maximum number of parallel workers")

    args = parser.parse_args()

    n_gpus = args.gpus
    max_workers = args.max_workers or n_gpus

    if args.test:
        configs = [("white", 3.0, 5)]
    else:
        configs = ALL_CONFIGS

    tasks = []

    for i, (noise, alpha, horizon) in enumerate(configs):
        gpu_id = i % n_gpus
        tasks.append((noise, alpha, horizon, gpu_id, args.mamba))

    total = len(tasks)
    mode = "Mamba only" if args.mamba else "6 fast models"

    print(f"\n{'=' * 60}")
    print(f"  Launching {total} configurations on {n_gpus} GPUs")
    print(f"  Mode: {mode}")
    print(f"  Max parallel workers: {max_workers}")
    print(f"{'=' * 60}\n")

    total_start = time.time()
    done = 0
    failed = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(run_single, task): task
            for task in tasks
        }

        for future in as_completed(futures):
            try:
                noise, alpha, horizon, retcode, elapsed = future.result()

                done += 1

                if retcode != 0:
                    failed += 1

                total_elapsed = time.time() - total_start
                remaining = total - done
                avg_time = total_elapsed / done if done > 0 else 0
                eta = remaining * avg_time / max_workers

                print(
                    f"\n  Progress: {done}/{total} done, "
                    f"{failed} failed, ETA: {eta / 60:.0f} min\n"
                )

            except Exception as error:
                done += 1
                failed += 1
                print(f"  EXCEPTION: {error}")

    total_time = time.time() - total_start

    print(f"\n\n{'=' * 60}")
    print("  All jobs finished")
    print(f"  Total: {done}, Failed: {failed}")
    print(f"  Time: {total_time / 3600:.1f} hours")
    print(f"{'=' * 60}")

    from summary import make_summary

    make_summary()


if __name__ == "__main__":
    main()