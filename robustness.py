import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time
import os
from torch.utils.data import DataLoader, Subset

from config import get_device
from data import generate_dataset, prepare_data
from models import GRUDetector
from train import FocalLoss
from sklearn.metrics import roc_auc_score
import warnings

warnings.filterwarnings("ignore")


def train_and_get_curves(model, train_dataset, val_dataset, device, epochs=20, bs=1024):
    model = model.to(device)

    nw = 4 if "cuda" in str(device) else 0
    train_dl = DataLoader(train_dataset, batch_size=bs, shuffle=True, drop_last=True, num_workers=nw, pin_memory=True)
    val_dl = DataLoader(val_dataset, batch_size=bs * 2, shuffle=False, num_workers=nw, pin_memory=True)

    crit = FocalLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    use_amp = "cuda" in str(device)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    history = {"train_loss": [], "val_auc": []}

    t0 = time.time()

    for ep in range(epochs):
        model.train()
        ep_loss = 0
        steps = 0

        for bx, by in train_dl:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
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

            ep_loss += loss.item()
            steps += 1

        avg_train_loss = ep_loss / max(steps, 1)
        history["train_loss"].append(avg_train_loss)

        model.eval()
        ps, ts = [], []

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
        except:
            auc = 0.5

        history["val_auc"].append(auc)

        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(
                f"   Epoch {ep + 1:2d} | "
                f"Loss: {avg_train_loss:.4f} | "
                f"AUC: {auc:.4f} | "
                f"Time: {time.time() - t0:.1f}s"
            )

    return history


def run_robustness_test():
    os.makedirs("plots", exist_ok=True)

    device = get_device(0)
    print(f"Device: {device}")

    print("\n[1] Generating dataset...")
    t0 = time.time()

    all_x = generate_dataset(n_series=35, alpha=3.0, noise_type="white")
    data = prepare_data(all_x, horizon=5, window=50)

    print(f"Data generation took {time.time() - t0:.1f}s")

    from models import SeqDataset

    full_train_ds = SeqDataset(data["seq_train"], data["y_train"])

    val_size = min(len(data["y_val"]), 10000)
    val_ds = SeqDataset(data["seq_val"][:val_size], data["y_val"][:val_size])

    max_samples = len(full_train_ds)
    print(f"\nTraining windows: {max_samples}")
    print(f"Validation size: {val_size}")

    sizes = [5000, 10000, 15000, 25000, 50000]
    sizes = [s for s in sizes if s <= max_samples]

    results = {}

    print("\n[2] Training...")
    for size in sizes:
        print(f"\n--- Training on {size} samples ---")

        subset_train = Subset(full_train_ds, range(size))
        model = GRUDetector()

        t0 = time.time()
        hist = train_and_get_curves(model, subset_train, val_ds, device, epochs=20, bs=1024)

        print(f"   >>> Done in {time.time() - t0:.1f}s")
        results[size] = hist

    print("\n[3] Saving plots...")

    plt.figure(figsize=(10, 6))
    for size in sizes:
        plt.plot(results[size]["train_loss"], label=f"{size} samples", linewidth=2)
    plt.title("Train Loss by Dataset Size")
    plt.xlabel("Epoch")
    plt.ylabel("Focal Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/learning_curves_loss.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    for size in sizes:
        plt.plot(results[size]["val_auc"], label=f"{size} samples", linewidth=2)
    plt.title("Validation ROC-AUC by Dataset Size")
    plt.xlabel("Epoch")
    plt.ylabel("ROC-AUC")
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/learning_curves_auc.png", dpi=300, bbox_inches="tight")
    plt.close()

    final_aucs = [results[size]["val_auc"][-1] for size in sizes]

    plt.figure(figsize=(10, 6))
    plt.plot(sizes, final_aucs, marker="o", markersize=8, linewidth=2)
    plt.title("Final Validation ROC-AUC by Dataset Size")
    plt.xlabel("Number of Training Samples")
    plt.ylabel("Final Validation ROC-AUC")
    plt.grid(True)
    plt.savefig("plots/plateau_auc.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("DONE")
    print("Plots saved to plots/")


if __name__ == "__main__":
    run_robustness_test()