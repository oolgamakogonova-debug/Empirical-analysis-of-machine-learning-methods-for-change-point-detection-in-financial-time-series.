import gc
import math
import os
import time
import warnings

import colorednoise as cn
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ALPHAS = [0.01, 0.05, 0.1, 0.5, 1.0, 1.5 * math.pi]
DTS = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
NOISES = ["white", "pink", "red", "blue", "black"]

HORIZON = 5
RELAXATION = 0
N_SERIES = 30
WINDOW = 50
MAX_SAMPLES = 20000
EPOCHS = 15
BATCH_SIZE = 1024

os.makedirs("results_stage_c_array", exist_ok=True)


def get_combo(task_id: int):
    combos = []

    for noise in NOISES:
        for alpha in ALPHAS:
            for dt in DTS:
                combos.append((noise, alpha, dt))

    if task_id < 0 or task_id >= len(combos):
        raise ValueError(f"task_id={task_id} is outside the valid range 0..{len(combos) - 1}")

    return combos[task_id]


def generate_series(n_series, alpha, noise_type, dt, T=30.0, seed=SEED):
    beta_map = {
        "white": 0,
        "pink": 1,
        "red": 2,
        "blue": -1,
        "black": 3,
    }

    n_steps = int(T / dt)

    if n_steps > 500000:
        n_steps = 500000

    if n_steps < 100:
        n_steps = 100

    sqrt_dt = np.sqrt(dt)
    rng = np.random.default_rng(seed)

    all_x = np.empty((n_series, n_steps), dtype=np.float32)

    for i in range(n_series):
        x = np.zeros(n_steps, dtype=np.float32)
        x[0] = rng.uniform(-0.5, 0.5)

        noise = cn.powerlaw_psd_gaussian(
            beta_map[noise_type],
            n_steps,
            random_state=np.random.RandomState(seed + i),
        )

        noise /= np.std(noise) + 1e-12

        for j in range(n_steps - 1):
            x[j + 1] = x[j] + np.sin(x[j]) * dt + alpha * noise[j] * sqrt_dt

        all_x[i] = x

    return all_x


def find_cps(x, min_plateau=10):
    k = np.round((x / np.pi - 1.0) / 2.0).astype(int)
    raw = np.where(np.diff(k) != 0)[0] + 1

    cps = []
    prev = 0

    for cp in raw:
        if cp - prev >= min_plateau:
            cps.append(cp)
            prev = cp

    return np.array(cps), k


def prepare(all_x, horizon=5, relaxation=0, window=50, max_samples=20000, seed=SEED):
    from numpy.lib.stride_tricks import as_strided

    n_series, n_steps = all_x.shape

    if n_steps <= window:
        return None

    n_per = n_steps - window + 1

    all_seq = []
    all_y = []

    for i in range(n_series):
        x = all_x[i]
        cps, k = find_cps(x)

        labels = np.zeros(n_steps, dtype=np.float32)

        for cp in cps:
            left = max(0, cp - horizon - relaxation)
            right = min(n_steps - 1, cp - horizon + relaxation)

            for idx in range(left, right + 1):
                if idx < cp:
                    labels[idx] = 1.0

        stable = ((2 * k + 1) * np.pi).astype(np.float32)

        dx = np.empty_like(x)
        dx[0] = 0.0
        dx[1:] = x[1:] - x[:-1]

        ch = np.column_stack([x, dx, x - stable, np.sin(x)])

        shape = (n_per, window, 4)
        strides = (ch.strides[0], ch.strides[0], ch.strides[1])

        windows = np.array(as_strided(ch, shape=shape, strides=strides))

        all_seq.append(windows)
        all_y.append(labels[window - 1:])

    seq = np.concatenate(all_seq, axis=0)
    y = np.concatenate(all_y, axis=0)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))

    limit = min(max_samples, len(y))

    seq = seq[perm][:limit]
    y = y[perm][:limit]

    n1 = int(0.8 * limit)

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
    def __init__(self, a=0.25, g=2.0):
        super().__init__()

        self.a = a
        self.g = g

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)
        at = self.a * targets + (1 - self.a) * (1 - targets)

        return (at * (1 - pt) ** self.g * bce).mean()


def quick_eval(data, epochs=15, bs=1024):
    model = GRUDet().to(DEVICE)

    nw = 4 if "cuda" in DEVICE else 0
    pin = "cuda" in DEVICE
    use_amp = "cuda" in DEVICE

    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    train_loader = DataLoader(
        SeqDS(data["seq_train"], data["y_train"]),
        batch_size=bs,
        shuffle=True,
        drop_last=True,
        num_workers=nw,
        pin_memory=pin,
    )

    val_loader = DataLoader(
        SeqDS(data["seq_val"], data["y_val"]),
        batch_size=bs * 2,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
    )

    crit = FocalLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    for _ in range(epochs):
        model.train()

        for bx, by in train_loader:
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
        for bx, by in val_loader:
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

    best_f1 = 0.0

    for thr in np.arange(0.1, 0.9, 0.02):
        f1 = f1_score(ts.astype(int), (ps >= thr).astype(int), zero_division=0)

        if f1 > best_f1:
            best_f1 = f1

    del model

    if "cuda" in DEVICE:
        torch.cuda.empty_cache()

    gc.collect()

    return round(float(auc), 4), round(float(best_f1), 4)


def main():
    task_id_str = os.environ.get("SLURM_ARRAY_TASK_ID")

    if task_id_str is None:
        raise RuntimeError("SLURM_ARRAY_TASK_ID is not set")

    task_id = int(task_id_str)
    noise, alpha, dt = get_combo(task_id)

    print(f"Device: {DEVICE}", flush=True)
    print(f"Task {task_id}: noise={noise}, alpha={alpha}, dt={dt}", flush=True)

    t0 = time.time()

    try:
        all_x = generate_series(N_SERIES, alpha, noise, dt=dt)

        data = prepare(
            all_x,
            horizon=HORIZON,
            relaxation=RELAXATION,
            window=WINDOW,
            max_samples=MAX_SAMPLES,
            seed=SEED,
        )

        if data is None:
            row = {
                "task_id": task_id,
                "noise": noise,
                "alpha": alpha,
                "dt": dt,
                "horizon": HORIZON,
                "relaxation": RELAXATION,
                "roc_auc": 0.5,
                "f1": 0.0,
                "status": "skip_short",
                "elapsed_sec": round(time.time() - t0, 2),
            }

            out_path = f"results_stage_c_array/result_{task_id:03d}_{noise}_a{alpha}_dt{dt}.csv"

            pd.DataFrame([row]).to_csv(out_path, index=False)

            print(f"Saved: {out_path}", flush=True)

            return

        pos_rate = float(data["y_train"].mean())

        print(
            f"Prepared | train={len(data['y_train'])} "
            f"val={len(data['y_val'])} "
            f"pos_rate={pos_rate:.4f}",
            flush=True,
        )

        if pos_rate < 0.005 or pos_rate > 0.995:
            auc = 0.5
            f1 = 0.0
            status = "degenerate"
        else:
            auc, f1 = quick_eval(data, epochs=EPOCHS, bs=BATCH_SIZE)
            status = "ok"

        row = {
            "task_id": task_id,
            "noise": noise,
            "alpha": alpha,
            "dt": dt,
            "horizon": HORIZON,
            "relaxation": RELAXATION,
            "pos_rate": round(pos_rate, 6),
            "roc_auc": auc,
            "f1": f1,
            "status": status,
            "elapsed_sec": round(time.time() - t0, 2),
        }

        out_path = f"results_stage_c_array/result_{task_id:03d}_{noise}_a{alpha}_dt{dt}.csv"

        pd.DataFrame([row]).to_csv(out_path, index=False)

        print(f"Saved: {out_path}", flush=True)

    except Exception as error:
        row = {
            "task_id": task_id,
            "noise": noise,
            "alpha": alpha,
            "dt": dt,
            "horizon": HORIZON,
            "relaxation": RELAXATION,
            "roc_auc": 0.5,
            "f1": 0.0,
            "status": f"error: {error}",
            "elapsed_sec": round(time.time() - t0, 2),
        }

        out_path = f"results_stage_c_array/result_{task_id:03d}_{noise}_a{alpha}_dt{dt}.csv"

        pd.DataFrame([row]).to_csv(out_path, index=False)

        print(f"ERROR: {error}", flush=True)
        print(f"Saved error row: {out_path}", flush=True)


if __name__ == "__main__":
    main()