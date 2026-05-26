import gc
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from models import SeqDataset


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


def train_torch(name, model, data, device, epochs=50, bs=1024, lr=1e-3, patience=10):
    model = model.to(device)

    is_cuda = "cuda" in str(device)
    pin = is_cuda
    nw = 8 if is_cuda else 0

    train_dl = DataLoader(
        SeqDataset(data["seq_train"], data["y_train"]),
        batch_size=bs,
        shuffle=True,
        drop_last=True,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=nw > 0,
    )

    val_dl = DataLoader(
        SeqDataset(data["seq_val"], data["y_val"]),
        batch_size=bs * 2,
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
        persistent_workers=nw > 0,
    )

    crit = FocalLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    use_amp = is_cuda
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    compiled = False

    if is_cuda and hasattr(torch, "compile") and "Mamba" not in name:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            compiled = True
            print(f"    {name}: torch.compile OK")
        except Exception:
            pass

    best_auc = 0
    best_state = None
    no_imp = 0
    t0 = time.time()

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

        if auc > best_auc:
            best_auc = auc
            src = model._orig_mod if compiled and hasattr(model, "_orig_mod") else model
            best_state = {k: v.cpu().clone() for k, v in src.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1

        sched.step()

        if ep % 5 == 0:
            elapsed = time.time() - t0
            print(f"    {name} ep={ep:3d} auc={auc:.4f} best={best_auc:.4f} [{elapsed:.0f}s]")

        if no_imp >= patience:
            elapsed = time.time() - t0
            print(f"    {name} early stop ep={ep} best={best_auc:.4f} [{elapsed:.0f}s]")
            break

    if best_state:
        src = model._orig_mod if compiled and hasattr(model, "_orig_mod") else model
        src.load_state_dict(best_state)

    raw = model._orig_mod if compiled and hasattr(model, "_orig_mod") else model
    raw.to(device)

    elapsed = time.time() - t0

    print(f"    {name} done best={best_auc:.4f} time={elapsed:.1f}s")

    return raw, best_auc, elapsed


def train_xgb(data, device):
    t0 = time.time()

    n_pos = data["y_train"].sum()
    n_neg = len(data["y_train"]) - n_pos

    device_param = {"device": "cuda"} if "cuda" in str(device) else {}

    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=n_neg / max(n_pos, 1),
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        verbosity=0,
        **device_param,
    )

    model.fit(
        data["flat_train"],
        data["y_train"],
        eval_set=[(data["flat_val"], data["y_val"])],
        verbose=False,
    )

    elapsed = time.time() - t0

    print(f"    XGBoost done time={elapsed:.1f}s")

    return model, elapsed


def get_probs(model, X, mtype="torch", device="cpu", bs=2048):
    if mtype == "xgboost":
        return model.predict_proba(X)[:, 1]

    model.eval()

    dl = DataLoader(
        SeqDataset(X, np.zeros(len(X))),
        batch_size=bs,
        shuffle=False,
    )

    ps = []
    use_amp = "cuda" in str(device)

    with torch.no_grad():
        for bx, _ in dl:
            bx = bx.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(bx)
            else:
                logits = model(bx)

            ps.append(torch.sigmoid(logits).cpu().numpy())

    return np.concatenate(ps)


def calc_metrics(model, data, mtype="torch", device="cpu"):
    X_test = data["flat_test"] if mtype == "xgboost" else data["seq_test"]
    X_val = data["flat_val"] if mtype == "xgboost" else data["seq_val"]

    probs = get_probs(model, X_test, mtype, device)
    probs_val = get_probs(model, X_val, mtype, device)

    y = data["y_test"].astype(int)

    best_thr = 0.5
    best_f1 = 0

    for thr in np.arange(0.05, 0.95, 0.01):
        f1 = f1_score(
            data["y_val"].astype(int),
            (probs_val >= thr).astype(int),
            zero_division=0,
        )

        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    preds = (probs >= best_thr).astype(int)

    try:
        auc = roc_auc_score(y, probs)
    except Exception:
        auc = 0.5

    try:
        pr_auc = average_precision_score(y, probs)
    except Exception:
        pr_auc = 0.0

    return {
        "threshold": round(best_thr, 3),
        "precision": round(precision_score(y, preds, zero_division=0), 4),
        "recall": round(recall_score(y, preds, zero_division=0), 4),
        "f1": round(f1_score(y, preds, zero_division=0), 4),
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "mcc": round(matthews_corrcoef(y, preds), 4),
    }


def save_results(csv_path, new_results, old_df=None):
    df_new = pd.DataFrame(new_results).T

    if old_df is not None:
        df = pd.concat([old_df, df_new])
        df = df[~df.index.duplicated(keep="last")]
    else:
        df = df_new

    df.to_csv(csv_path)

    print(f"  Saved: {csv_path}")

    return df