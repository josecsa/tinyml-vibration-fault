"""Float MLP training (PyTorch) on standardised log band energies."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

HIDDEN = (32, 16)


def make_mlp(n_in: int, n_out: int, hidden: tuple[int, ...] = HIDDEN) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(n_in, h), nn.ReLU()]
        n_in = h
    layers.append(nn.Linear(n_in, n_out))
    return nn.Sequential(*layers)


def train(
    f: np.ndarray, y: np.ndarray, n_classes: int, epochs: int = 60, seed: int = 0
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Returns float weights and biases with the input standardisation folded into layer 1."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean, std = f.mean(0), f.std(0) + 1e-6
    xt = torch.from_numpy((f - mean) / std)
    yt = torch.from_numpy(y).long()
    counts = np.bincount(y, minlength=n_classes)
    weight = torch.tensor(len(y) / (n_classes * counts), dtype=torch.float32)
    net = make_mlp(f.shape[1], n_classes)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    for _ in range(epochs):
        perm = torch.from_numpy(rng.permutation(len(yt)))
        for i in range(0, len(perm), 128):
            b = perm[i : i + 128]
            opt.zero_grad()
            loss_fn(net(xt[b]), yt[b]).backward()
            opt.step()
        sched.step()
    lin = [m for m in net if isinstance(m, nn.Linear)]
    ws = [m.weight.detach().numpy().astype(np.float64) for m in lin]
    bs = [m.bias.detach().numpy().astype(np.float64) for m in lin]
    # fold (f - mean) / std into the first layer
    bs[0] = bs[0] - ws[0] @ (mean / std)
    ws[0] = ws[0] / std
    return ws, bs


def forward_float(f: np.ndarray, ws: list[np.ndarray], bs: list[np.ndarray]) -> np.ndarray:
    a = f.astype(np.float64)
    for i, (w, b) in enumerate(zip(ws, bs)):
        a = a @ w.T + b
        if i < len(ws) - 1:
            a = np.maximum(a, 0)
    return a
