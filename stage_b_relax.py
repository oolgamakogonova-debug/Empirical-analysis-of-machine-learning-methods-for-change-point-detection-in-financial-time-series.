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
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

SEED = 42


def fix_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


fix_seed()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

os.makedirs("plots", exist_ok=True)
os.makedirs("results_stage_b", exist_ok=True)


def generate_series(n_series, alpha, noise_type, dt=0.01, T=30.0, seed=SEED):
    beta_map = {
        "white": 0,
        "pink": 1,
        "red": 2,
        "blue": -1,
        "black": 3,
    }

    n_steps = int(T / dt)
    sqrt_dt = np.sqrt(dt)
    rng = np.random.default_rng(seed)

    all_x = np.empty((n_series, n_steps), dtype=np.float32)

    for i in range(n_series):
        x = np.zeros(n_steps)
        x[0] = rng.uniform(-0.5, 0.5)

        noise = cn.powerlaw_psd_gaussian(
            beta_map[noise_type],
            n_steps,
            random_state=np.random.RandomState(seed + i),
        )

        noise /= np.std(noise) + 1e-12

        for j in range(n_steps - 1):
            x[j + 1] = x[j] + np.sin(x[j]) * dt + alpha * noise[j] * sqrt_dt

        all_x[i] = x.astype(np.float32)

    return all_x


def find_changepoints(x, min_plateau=10):
    k = np.round((x / np.pi - 1.0) / 2.0).astype(int)
    raw_cp = np.where(np.diff(k) != 0)[0] + 1

    cps = []
    prev = 0

    for cp in raw_cp:
        if cp - prev >= min_plateau:
            cps.append(cp)
            prev = cp

    return np.array(cps), k


def make_labels(n_steps, cps, horizon, relaxation):
    labels = np.zeros(n_steps, dtype=np.float32)

    for cp in cps:
        left_i = max(0, cp - horizon - relaxation)
        right_i = min(n_steps - 1, cp - horizon + relaxation)

        for i in range(left_i, right_i + 1):
            if i < cp:
                labels[i] = 1

    return labels


def prepare_data(all_x, horizon, relaxation, window=50, max_samples=25000, seed=SEED):
    from numpy.lib.stride_tricks import as_strided

    n_series, n_steps = all_x.shape
    n_per = n_steps - window + 1

    all_seq = []
    all_y = []

    for i in range(n_series):
        x = all_x[i]
        cps, k = find_changepoints(x)
        labels = make_labels(n_steps, cps, horizon, relaxation)

        stable = ((2 * k + 1) * np.pi).astype(np.float32)

        dx = np.empty_like(x)
        dx[0] = 0
        dx[1:] = x[1:] - x[:-1]

        ch = np.column_stack([x, dx, x - stable, np.sin(x)])

        shape = (n_per, window, 4)
        strides = (ch.strides[0], ch.strides[0], ch.strides[1])

        windows = np.array(as_strided(ch, shape=shape, strides=strides))

        all_seq.append(windows)
        all_y.append(labels[window - 1:])

    seq = np.concatenate(all_seq)
    y = np.concatenate(all_y)

    del all_seq, all_y

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))

    limit = min(max_samples, len(y))

    seq = seq[perm][:limit]
    y = y[perm][:limit]

    n1 = int(0.80 * limit)

    return {
        "seq_train": seq[:n1],
        "y_train": y[:n1],
        "seq_val": seq[n1:],
        "y_val": y[n1:],
    }


class SeqDS(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class GRUDet(nn.Module):
    def __init__(self, inp=4, hid=128, layers=2, drop=0.2):
        super().__init__()

        self.rnn = nn.GRU(
            inp,
            hid,
            layers,
            batch_first=True,
            dropout=drop,
            bidirectional=True,
        )

        self.head = nn.Sequential(
            nn.Linear(hid * 2, hid),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(hid, hid // 2),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(hid // 2, 1),
        )

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output[:, -1, :]).squeeze(-1)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.a = alpha
        self.g = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)
        at = self.a * targets + (1 - self.a) * (1 - targets)

        return (at * (1 - pt) ** self.g * bce).mean()


def quick_train_eval(data, epochs=15, bs=1024):
    fix_seed()

    model = GRUDet().to(DEVICE)

    is_cuda = "cuda" in DEVICE
    nw = 4 if is_cuda else 0

    train_dl = DataLoader(
        SeqDS(data["seq_train"], data["y_train"]),
        batch_size=bs,
        shuffle=True,
        drop_last=True,
        num_workers=nw,
        pin_memory=is_cuda,
    )

    val_dl = DataLoader(
        SeqDS(data["seq_val"], data["y_val"]),
        batch_size=bs * 2,
        shuffle=False,
        num_workers=nw,
        pin_memory=is_cuda,
    )

    crit = FocalLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    use_amp = is_cuda
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    for ep in range(epochs):
        model.train()

        for bx, by in train_dl:
            bx = bx.to(DEVICE, non_blocking=True)
            by = by.to(DEVICE, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    loss = crit(model(bx), by)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            else:
                loss = crit(model(bx), by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

    model.eval()

    ps = []
    ts = []

    with torch.no_grad():
        for bx, by in val_dl:
            bx = bx.to(DEVICE, non_blocking=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(bx)
            else:
                logits = model(bx)

            ps.append(torch.sigmoid(logits).cpu().numpy())
            ts.append(by.numpy())

    ps = np.concatenate(ps)
    ts = np.concatenate(ts)

    try:
        auc = roc_auc_score(ts, ps)
    except Exception:
        auc = 0.5

    best_f1 = 0
    best_thr = 0.5

    for thr in np.arange(0.1, 0.9, 0.02):
        f1 = f1_score(ts.astype(int), (ps >= thr).astype(int), zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    preds = (ps >= best_thr).astype(int)
    yi = ts.astype(int)

    metrics = {
        "roc_auc": round(auc, 4),
        "f1": round(best_f1, 4),
        "precision": round(precision_score(yi, preds, zero_division=0), 4),
        "recall": round(recall_score(yi, preds, zero_division=0), 4),
    }

    del model, train_dl, val_dl, crit, opt, scaler
    del ps, ts, preds, yi

    if is_cuda:
        torch.cuda.empty_cache()

    gc.collect()

    return metrics


def run_stage_b():
    horizons = [1, 2, 5, 10, 20, 50, 100]
    relaxations = [0, 1, 2, 3, 4, 5]
    noises = ["white", "pink", "red", "blue", "black"]

    alpha = 3.0
    dt = 0.01
    n_series = 40

    progress_path = "results_stage_b/stage_b_progress.csv"

    done_keys = set()
    all_rows = []

    if os.path.exists(progress_path):
        old = pd.read_csv(progress_path)
        all_rows = old.to_dict("records")

        for _, row in old.iterrows():
            done_keys.add(f"{row['noise']}_{row['horizon']}_{row['relaxation']}")

        print(f"Found {len(done_keys)} completed cells. Continuing from progress file.")

    total = len(noises) * len(horizons) * len(relaxations)
    current = 0

    for noise in noises:
        print(f"\n{'=' * 60}")
        print(f"  Noise: {noise}")
        print(f"{'=' * 60}")

        t0 = time.time()

        all_x = generate_series(n_series, alpha, noise, dt=dt)
        print(f"  Generation: {time.time() - t0:.1f}s, shape={all_x.shape}")

        for h in horizons:
            for r in relaxations:
                current += 1
                key = f"{noise}_{h}_{r}"

                if key in done_keys:
                    print(f"  [{current}/{total}] {noise} h={h} r={r} -> SKIP")
                    continue

                t1 = time.time()

                data = prepare_data(all_x, horizon=h, relaxation=r)

                n_train = len(data["y_train"])
                n_val = len(data["y_val"])
                pos_train = data["y_train"].mean()
                pos_val = data["y_val"].mean()

                print(f"\n  [{current}/{total}] {noise} h={h} relaxation={r}")
                print(
                    f"    train={n_train} val={n_val} "
                    f"pos_train={pos_train:.4f} pos_val={pos_val:.4f}",
                    end="",
                )

                if pos_train < 0.005 or pos_train > 0.995:
                    print(" -> SKIP: degenerate split")

                    metrics = {
                        "roc_auc": 0.5,
                        "f1": 0,
                        "precision": 0,
                        "recall": 0,
                    }

                else:
                    metrics = quick_train_eval(data)
                    print(
                        f" -> AUC={metrics['roc_auc']:.4f} "
                        f"F1={metrics['f1']:.4f}",
                        end="",
                    )

                elapsed = time.time() - t1

                print(f" [{elapsed:.1f}s]")

                row = {
                    "noise": noise,
                    "alpha": alpha,
                    "dt": dt,
                    "horizon": h,
                    "relaxation": r,
                    "n_train": n_train,
                    "n_val": n_val,
                    "pos_rate_train": round(pos_train, 4),
                    "pos_rate_val": round(pos_val, 4),
                    **metrics,
                    "time_sec": round(elapsed, 1),
                }

                all_rows.append(row)

                pd.DataFrame(all_rows).to_csv(progress_path, index=False)

                del data
                gc.collect()

        del all_x

        if "cuda" in DEVICE:
            torch.cuda.empty_cache()

        gc.collect()

    print("\n\n=== Building heatmaps ===")

    df = pd.DataFrame(all_rows)
    df.to_csv("results_stage_b/stage_b_final.csv", index=False)

    try:
        import seaborn as sns
        has_sns = True
    except ImportError:
        has_sns = False
        print("seaborn was not found. Using matplotlib instead.")

    for noise in noises:
        sub = df[df["noise"] == noise]

        if len(sub) == 0:
            continue

        for metric_name in ["roc_auc", "f1"]:
            matrix = np.full((len(horizons), len(relaxations)), np.nan)

            for _, row in sub.iterrows():
                try:
                    i = horizons.index(int(row["horizon"]))
                    j = relaxations.index(int(row["relaxation"]))
                    matrix[i, j] = row[metric_name]
                except (ValueError, KeyError):
                    pass

            matrix = np.nan_to_num(matrix, nan=0.5)

            plt.figure(figsize=(10, 8))

            if has_sns:
                sns.heatmap(
                    matrix,
                    annot=True,
                    fmt=".3f",
                    cmap="YlOrRd",
                    xticklabels=relaxations,
                    yticklabels=horizons,
                    vmin=0.4,
                    vmax=1.0,
                    cbar_kws={"label": f"Validation {metric_name.upper()}"},
                )

            else:
                plt.imshow(
                    matrix,
                    aspect="auto",
                    cmap="YlOrRd",
                    origin="upper",
                    vmin=0.4,
                    vmax=1.0,
                )

                plt.colorbar(label=f"Validation {metric_name.upper()}")

                for ii in range(len(horizons)):
                    for jj in range(len(relaxations)):
                        plt.text(
                            jj,
                            ii,
                            f"{matrix[ii, jj]:.3f}",
                            ha="center",
                            va="center",
                            fontsize=9,
                        )

                plt.xticks(range(len(relaxations)), relaxations)
                plt.yticks(range(len(horizons)), horizons)

            nice_name = "ROC-AUC" if metric_name == "roc_auc" else "F1-score"

            plt.title(
                f"{nice_name}: Prediction Horizon vs Relaxation Window\n"
                f"Noise: {noise}, alpha={alpha}, dt={dt}"
            )
            plt.xlabel("Relaxation Window")
            plt.ylabel("Prediction Horizon")
            plt.tight_layout()

            fname = f"plots/heatmap_{noise}_{metric_name}.png"
            plt.savefig(fname, dpi=300)
            plt.close()

            print(f"  Saved: {fname}")

    print(f"\n\nTotal: {len(df)} cells in results_stage_b/stage_b_final.csv")

    print("\n=== Mean ROC-AUC by noise type ===")

    ok = df[df["roc_auc"] > 0.5]

    if len(ok) > 0:
        pivot = ok.pivot_table(
            values="roc_auc",
            index="horizon",
            columns="noise",
            aggfunc="mean",
        )

        print(pivot.round(4).to_string())

    print("\n=== Mean ROC-AUC: horizon vs relaxation across all noise types ===")

    if len(ok) > 0:
        pivot2 = ok.pivot_table(
            values="roc_auc",
            index="horizon",
            columns="relaxation",
            aggfunc="mean",
        )

        print(pivot2.round(4).to_string())


if __name__ == "__main__":
    t_total = time.time()

    run_stage_b()

    total_min = (time.time() - t_total) / 60

    print(f"\n\nTotal time: {total_min:.1f} min ({total_min / 60:.1f} h)")