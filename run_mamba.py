import argparse
import time

from config import ALL_CONFIGS
from run_worker import run_one


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--test", action="store_true")

    args = parser.parse_args()

    if args.test:
        configs = [("white", 3.0, 5)]
    else:
        configs = ALL_CONFIGS

    total = len(configs)
    total_start = time.time()

    for i, (noise, alpha, horizon) in enumerate(configs):
        print(f"\n\n>>> Mamba [{i + 1}/{total}] noise={noise} alpha={alpha} h={horizon}")

        run_one(
            noise,
            alpha,
            horizon,
            gpu_id=args.gpu,
            mamba_only=True,
        )

        elapsed = time.time() - total_start
        done = i + 1
        avg_time = elapsed / done
        eta = (total - done) * avg_time

        print(
            f"  [{done}/{total}] "
            f"elapsed={elapsed / 3600:.1f}h "
            f"ETA={eta / 3600:.1f}h"
        )

    total_time = time.time() - total_start

    print(f"\n\n{'=' * 60}")
    print(f"  Mamba jobs finished. Time: {total_time / 3600:.1f} hours")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()