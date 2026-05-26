import gc
import os
import time
import warnings

import colorednoise as cn
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NOISES = ["white", "pink", "red", "blue", "black"]
HORIZONS = [1, 2, 5, 10, 20, 50, 100]
RELAXATIONS = [0, 1, 2, 3, 4, 5]

ALPHA = 3.0
DT = 0.01
N_SERIES = 40
WINDOW = 50
MAX_SAMPLES = 25000
EPOCHS = 15
BATCH_SIZE = 1024

os.makedirs("results_stage_b_array", exist_ok=True)


def get_combo(task_id: int):
    combos = []

    for noise in NOISES:
        for horizon in HORIZONS:
            for relaxation in RELAXATIONS:
                combos.append((noise, horizon, relaxation))

    if task_id < 0 or task_id >= len(combos):
        raise ValueError(f"task_id={task_id} is outside the valid range 0..{len(combos) - 1}")

    return combos[task_id]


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
        x = np.zeros(n_steps, dtype=np.float32)
        x[0] = rng.uniform(-0.5, 0.5)

        noise = cn.powerlaw_psd_gaussian(
            beta_map[noise_type],
            n_steps,
            random_state=np.random.RandomState(seed + i),
        )

        noise = noise / (np.std(noise) + 1e-12)

        for j in range(n_steps - 1):
            x[j + 1] = x[j] + np.sin(x[j]) * dt + alpha * noise[j] * sqrt_dt

        all_x[i] = x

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


def make_labels_with_relaxation(n_steps, cps, horizon, relaxation):
    labels = np.zeros(n_steps, dtype=np.float32)

    for cp in cps:
        left_i = max(0, cp - horizon - relaxation)
        right_i = min(n_steps - 1, cp - horizon + relaxation)

        for i in range(left_i, right_i + 1):
            if i < cp:
                labels[i] = 1.0

    return labels


def prepare_data_relax(all_x, horizon, relaxation, window=50, max_samples=25000, seed=SEED):
    from numpy.lib.stride_tricks import as_strided

    n_series, n_steps = all_x.shape
    n_per = n_steps - window + 1

    all_seq = []
    all_y = []

    for i in range(n_series):
        x = all_x[i]
        cps, k = find_changepoints(x)
        labels = make_labels_with_relaxation(n_steps, cps, horizon, relaxation)

        stable = ((2 * k + 1) * np.pi).astype(np.float32)

        dx = np.empty_like(x)
        dx[0] = 0.0
        dx[1:] = x[1:] - x[:-1]

        ch = np.column_stack([x, dx, x - stable, np.sin(x)])

        shape = (n_per, window, 4)
        strides = (ch.strides[0], ch.strides[0], ch.strides[1])

        windows = np.array(as_strided(ch, shape=shape, strides=strides))
        win_labels = labels[window - 1:]

        all_seq.append(windows)
        all_y.append(win_labels)

    seq = np.concatenate(all_seq, axis=0)
    y = np.concatenate(all_y, axis=0)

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


def quick_train_eval(data, device=DEVICE, epochs=15, bs=1024):
    model = GRUDet().to(device)

    nw = 4 if "cuda" in device else 0
    pin = "cuda" in device
    use_amp = "cuda" in device

    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    train_dl = DataLoader(
        SeqDS(data["seq_train"], data["y_train"]),
        batch_size=bs,
        shuffle=True,
        drop_last=True,
        num_workers=nw,
        pin_memory=pin,
    )

    val_dl = DataLoader(
        SeqDS(data["seq_val"], data["y_val"]),
        batch_size=bs * 2,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
    )

    crit = FocalLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    for ep in range(epochs):
        model.train()

        for bx, by in train_dl:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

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
            bx = bx.to(device, non_blocking=True)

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
    best_thr = 0.5

    for thr in np.arange(0.1, 0.9, 0.02):
        preds_thr = (ps >= thr).astype(int)
        f1 = f1_score(ts.astype(int), preds_thr, zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    preds = (ps >= best_thr).astype(int)
    yi = ts.astype(int)

    metrics = {
        "roc_auc": round(float(auc), 4),
        "f1": round(float(best_f1), 4),
        "precision": round(float(precision_score(yi, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(yi, preds, zero_division=0)), 4),
        "threshold": round(float(best_thr), 2),
    }

    del model

    if "cuda" in device:
        torch.cuda.empty_cache()

    gc.collect()

    return metrics


def main():
    task_id_str = os.environ.get("SLURM_ARRAY_TASK_ID")

    if task_id_str is None:
        raise RuntimeError("SLURM_ARRAY_TASK_ID is not set")

    task_id = int(task_id_str)
    noise, horizon, relaxation = get_combo(task_id)

    print(f"Device: {DEVICE}", flush=True)
    print(
        f"Task {task_id}: noise={noise}, horizon={horizon}, relaxation={relaxation}",
        flush=True,
    )

    t0 = time.time()

    all_x = generate_series(N_SERIES, ALPHA, noise, dt=DT)
    print(f"Generated series in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()

    data = prepare_data_relax(
        all_x,
        horizon=horizon,
        relaxation=relaxation,
        window=WINDOW,
        max_samples=MAX_SAMPLES,
        seed=SEED,
    )

    pos_rate = float(data["y_train"].mean())

    print(
        f"Prepared data in {time.time() - t1:.1f}s | "
        f"train={len(data['y_train'])} val={len(data['y_val'])} pos_rate={pos_rate:.4f}",
        flush=True,
    )

    if pos_rate < 0.005 or pos_rate > 0.995:
        metrics = {
            "roc_auc": 0.5,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "threshold": 0.5,
            "status": "degenerate_skip",
        }

        print("Degenerate split, skipping training.", flush=True)

    else:
        t2 = time.time()

        metrics = quick_train_eval(
            data,
            device=DEVICE,
            epochs=EPOCHS,
            bs=BATCH_SIZE,
        )

        metrics["status"] = "ok"

        print(
            f"Done training in {time.time() - t2:.1f}s | "
            f"AUC={metrics['roc_auc']:.4f} F1={metrics['f1']:.4f}",
            flush=True,
        )

    row = {
        "task_id": task_id,
        "noise": noise,
        "alpha": ALPHA,
        "dt": DT,
        "horizon": horizon,
        "relaxation": relaxation,
        "pos_rate": round(pos_rate, 6),
        **metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = (
        "results_stage_b_array/"
        f"result_{task_id:03d}_{noise}_h{horizon}_r{relaxation}.csv"
    )

    pd.DataFrame([row]).to_csv(out_path, index=False)

    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()