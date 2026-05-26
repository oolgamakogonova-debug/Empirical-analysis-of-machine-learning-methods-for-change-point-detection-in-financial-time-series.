import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class LSTMDetector(nn.Module):
    def __init__(self, inp=4, hid=128, layers=2, drop=0.2):
        super().__init__()

        self.rnn = nn.LSTM(
            inp,
            hid,
            layers,
            batch_first=True,
            dropout=drop if layers > 1 else 0,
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


class GRUDetector(nn.Module):
    def __init__(self, inp=4, hid=128, layers=2, drop=0.2):
        super().__init__()

        self.rnn = nn.GRU(
            inp,
            hid,
            layers,
            batch_first=True,
            dropout=drop if layers > 1 else 0,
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


class TransformerDetector(nn.Module):
    def __init__(self, inp=4, d=64, nhead=4, layers=3, drop=0.1):
        super().__init__()

        self.proj = nn.Linear(inp, d)

        pe = torch.zeros(1000, d)
        pos = torch.arange(1000).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)

        self.register_buffer("pe", pe.unsqueeze(0))

        encoder_layer = nn.TransformerEncoderLayer(
            d,
            nhead,
            dim_feedforward=256,
            dropout=drop,
            batch_first=True,
            activation="gelu",
        )

        self.enc = nn.TransformerEncoder(encoder_layer, layers)

        self.head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d // 2, 1),
        )

    def forward(self, x):
        x = self.proj(x) + self.pe[:, : x.size(1)]
        encoded = self.enc(x)
        return self.head(encoded[:, -1, :]).squeeze(-1)


class GRN(nn.Module):
    def __init__(self, d, drop=0.1):
        super().__init__()

        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.gate = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = F.elu(self.fc1(x))
        h = self.drop(self.fc2(h))
        return self.norm(x + torch.sigmoid(self.gate(h)) * h)


class TFTDetector(nn.Module):
    def __init__(self, inp=4, d=64, nhead=4, drop=0.1):
        super().__init__()

        self.proj = nn.Linear(inp, d)
        self.grn1 = GRN(d, drop)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.attn = nn.MultiheadAttention(d, nhead, dropout=drop, batch_first=True)
        self.grn2 = GRN(d, drop)

        self.head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d // 2, 1),
        )

    def forward(self, x):
        _, seq_len, _ = x.shape

        x = self.grn1(self.proj(x))
        h, _ = self.lstm(x)

        mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
        attn_output, _ = self.attn(h, h, h, attn_mask=mask)

        x = self.grn2(attn_output + h)

        return self.head(x[:, -1, :]).squeeze(-1)


class PatchTSTDetector(nn.Module):
    def __init__(self, inp=4, d=64, patch_len=10, stride=5, nhead=4, layers=3, drop=0.1):
        super().__init__()

        self.patch_len = patch_len
        self.stride = stride

        self.patch_proj = nn.Linear(patch_len * inp, d)
        self.pos_emb = nn.Parameter(torch.randn(1, 50, d) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=nhead,
            dim_feedforward=d * 4,
            dropout=drop,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.norm = nn.LayerNorm(d)

        self.head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d // 2, 1),
        )

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        patches = []

        for start in range(0, seq_len - self.patch_len + 1, self.stride):
            patch = x[:, start : start + self.patch_len, :]
            patches.append(patch.reshape(batch_size, -1))

        patches = torch.stack(patches, dim=1)
        n_patches = patches.size(1)

        x = self.patch_proj(patches) + self.pos_emb[:, :n_patches, :]
        x = self.encoder(x)
        x = self.norm(x[:, -1, :])

        return self.head(x).squeeze(-1)


class MambaBlock(nn.Module):
    def __init__(self, d, d_state=16, d_conv=4, expand=2, drop=0.1):
        super().__init__()

        inner_dim = d * expand

        self.inner_dim = inner_dim
        self.d_state = d_state

        self.in_proj = nn.Linear(d, 2 * inner_dim, bias=False)
        self.conv = nn.Conv1d(
            inner_dim,
            inner_dim,
            d_conv,
            padding=d_conv - 1,
            groups=inner_dim,
        )
        self.x_proj = nn.Linear(inner_dim, 2 * d_state + 1, bias=False)

        A = torch.arange(1, d_state + 1, dtype=torch.float)
        self.A_log = nn.Parameter(
            torch.log(A).unsqueeze(0).expand(inner_dim, -1).clone()
        )

        self.D = nn.Parameter(torch.ones(inner_dim))
        self.out_proj = nn.Linear(inner_dim, d, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        xz = self.in_proj(x)
        xb, z = xz.chunk(2, dim=-1)

        xc = self.conv(xb.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        xc = F.silu(xc)

        params = self.x_proj(xc)

        B_param = params[..., : self.d_state]
        C_param = params[..., self.d_state : 2 * self.d_state]
        dt = F.softplus(params[..., -1])

        A = -torch.exp(self.A_log)
        h = xc.new_zeros(batch_size, self.inner_dim, self.d_state)

        outputs = []

        for t in range(seq_len):
            dt_t = dt[:, t].unsqueeze(-1).unsqueeze(-1)

            h = (
                torch.exp(A.unsqueeze(0) * dt_t) * h
                + xc[:, t, :].unsqueeze(-1)
                * B_param[:, t, :].unsqueeze(1)
                * dt_t
            )

            outputs.append((h * C_param[:, t, :].unsqueeze(1)).sum(-1))

        y = torch.stack(outputs, dim=1)
        y = y + xc * self.D

        return self.drop(self.out_proj(y * F.silu(z)))


class MambaDetector(nn.Module):
    def __init__(self, inp=4, d=48, d_state=8, layers=2, drop=0.1):
        super().__init__()

        self.proj = nn.Linear(inp, d)

        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d),
                    MambaBlock(d, d_state, drop=drop),
                )
                for _ in range(layers)
            ]
        )

        self.norm = nn.LayerNorm(d)

        self.head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d // 2, 1),
        )

    def forward(self, x):
        x = self.proj(x)

        for block in self.blocks:
            x = x + block(x)

        x = self.norm(x)

        return self.head(x[:, -1, :]).squeeze(-1)


FAST_MODELS = {
    "LSTM": LSTMDetector,
    "GRU": GRUDetector,
    "Transformer": TransformerDetector,
    "TFT": TFTDetector,
    "PatchTST": PatchTSTDetector,
}

SLOW_MODELS = {
    "Mamba": MambaDetector,
}