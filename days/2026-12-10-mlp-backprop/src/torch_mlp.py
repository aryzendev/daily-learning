"""Xuddi shu MLP'ning PyTorch versiyasi (autograd bilan solishtirish uchun)."""
import numpy as np
import torch
from torch import nn


def build(sizes):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def copy_from_numpy(model, mlp):
    """NumPy modeli og'irliklarini PyTorch modeliga ko'chiradi (W transponirlanadi)."""
    linears = [m for m in model if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for lin, W, b in zip(linears, mlp.W, mlp.b):
            lin.weight.copy_(torch.tensor(W.T, dtype=torch.float64))
            lin.bias.copy_(torch.tensor(b, dtype=torch.float64))
    return linears


def train(sizes, X, y, Xv, yv, epochs=60, lr=0.1, batch=64, seed=0):
    torch.manual_seed(seed)
    model = build(sizes)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    Xvt = torch.tensor(Xv, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    hist = {"loss": [], "val_acc": []}
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for s in range(0, len(Xt), batch):
            j = perm[s:s + batch]
            opt.zero_grad()
            lossf(model(Xt[j]), yt[j]).backward()
            opt.step()
        with torch.no_grad():
            hist["loss"].append(lossf(model(Xt), yt).item())
            hist["val_acc"].append((model(Xvt).argmax(1).numpy() == yv).mean())
    return model, hist
