import gc

import colorednoise as cn
import numpy as np

from config import SEED


def generate_dataset(n_series, alpha, noise_type, dt=0.01, T=30.0, seed=SEED):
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


def prepare_data(all_x, horizon=1, window=50, min_plateau=10, seed=SEED):
    from numpy.lib.stride_tricks import as_strided

    n_series, n_steps = all_x.shape
    n_per = n_steps - window + 1

    all_seq = []
    all_y = []

    for i in range(n_series):
        x = all_x[i]
        k = np.round((x / np.pi - 1.0) / 2.0).astype(int)

        mask = np.zeros(n_steps, dtype=np.int8)
        raw_cp = np.where(np.diff(k) != 0)[0] + 1

        prev = 0
        for cp in raw_cp:
            if cp - prev >= min_plateau:
                mask[cp] = 1
                prev = cp

        labels = np.zeros(n_steps, dtype=np.float32)
        for cp in np.where(mask == 1)[0]:
            lo = max(0, cp - horizon)
            labels[lo:cp] = 1

        stable = ((2 * k + 1) * np.pi).astype(np.float32)

        dx = np.empty_like(x)
        dx[0] = 0
        dx[1:] = x[1:] - x[:-1]

        ch = np.column_stack([x, dx, x - stable, np.sin(x)])

        shape = (n_per, window, 4)
        strides = (ch.strides[0], ch.strides[0], ch.strides[1])
        windows = np.array(as_strided(ch, shape=shape, strides=strides))

        win_labels = labels[window - 1:]

        all_seq.append(windows)
        all_y.append(win_labels)

    seq = np.concatenate(all_seq)
    y = np.concatenate(all_y)

    del all_seq, all_y

    rng = np.random.default_rng(seed)
    ptr = len(y)
    perm = rng.permutation(ptr)

    seq = seq[perm]
    y = y[perm]

    flat = seq.reshape(ptr, -1)

    xw = seq[:, :, 0]
    dxw = seq[:, :, 1]

    agg = np.column_stack(
        [
            xw.mean(1),
            xw.std(1),
            xw.min(1),
            xw.max(1),
            dxw.mean(1),
            dxw.std(1),
            dxw.min(1),
            dxw.max(1),
        ]
    )

    flat = np.hstack([flat, agg])

    n1 = int(0.70 * ptr)
    n2 = int(0.15 * ptr)

    data = {
        "seq_train": seq[:n1],
        "seq_val": seq[n1 : n1 + n2],
        "seq_test": seq[n1 + n2 :],
        "flat_train": flat[:n1],
        "flat_val": flat[n1 : n1 + n2],
        "flat_test": flat[n1 + n2 :],
        "y_train": y[:n1],
        "y_val": y[n1 : n1 + n2],
        "y_test": y[n1 + n2 :],
    }

    del seq, flat, y
    gc.collect()

    print(f"  samples={ptr}, positive_rate={data['y_train'].mean():.4f}")

    return data