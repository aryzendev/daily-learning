"""PyTorch'da o'qitiladigan kichik modellar: attention modeli va bag-of-embeddings baseline.

Vazifa — "kalit-qiymat eslab qolish" (associative recall): ketma-ketlikda P ta (kalit, qiymat)
juftligi va oxirida so'rov kaliti bor; model shu kalitga tegishli qiymatni topishi kerak.
"""
import math
import numpy as np
import torch
import torch.nn as nn


def make_data(n, P=6, n_keys=16, n_vals=8, seed=0):
    """Har bir misolda P ta TURLI kalit. Token = (kalit, qiymat). So'rov tokeni: (q, NULL)."""
    rng = np.random.default_rng(seed)
    keys = np.stack([rng.permutation(n_keys)[:P] for _ in range(n)])       # (n,P)
    vals = rng.integers(0, n_vals, size=(n, P))
    pos = rng.integers(0, P, size=n)                                      # qaysi kalit so'raladi
    q = keys[np.arange(n), pos]
    y = vals[np.arange(n), pos]
    K = np.concatenate([keys, q[:, None]], axis=1)                        # (n,P+1)
    V = np.concatenate([vals, np.full((n, 1), n_vals)], axis=1)           # NULL = n_vals
    return (torch.tensor(K), torch.tensor(V)), torch.tensor(y), pos


class TorchMHSA(nn.Module):
    """NumPy'dagi MultiHeadSelfAttention bilan bir xil formula (qo'lda, nn.MultiheadAttention'siz)."""

    def __init__(self, D, H):
        super().__init__()
        self.H, self.dh = H, D // H
        self.Wq, self.Wk, self.Wv, self.Wo = (nn.Linear(D, D, bias=False) for _ in range(4))

    def forward(self, X, return_attn=False):
        B, T, D = X.shape
        sp = lambda Z: Z.view(B, T, self.H, self.dh).transpose(1, 2)
        Q, K, V = sp(self.Wq(X)), sp(self.Wk(X)), sp(self.Wv(X))
        A = torch.softmax(Q @ K.transpose(-1, -2) / math.sqrt(self.dh), dim=-1)
        O = (A @ V).transpose(1, 2).reshape(B, T, D)
        Y = self.Wo(O)
        return (Y, A) if return_attn else Y


class Embed(nn.Module):
    def __init__(self, D, n_keys=16, n_vals=8):
        super().__init__()
        self.ek, self.ev = nn.Embedding(n_keys, D), nn.Embedding(n_vals + 1, D)

    def forward(self, tok):
        k, v = tok
        return self.ek(k) + self.ev(v)


class AttnModel(nn.Module):
    """Embedding -> self-attention (+ residual) -> oxirgi pozitsiyadan chiqish."""

    def __init__(self, D=32, H=2, n_vals=8):
        super().__init__()
        self.emb, self.att, self.out = Embed(D), TorchMHSA(D, H), nn.Linear(D, n_vals)

    def forward(self, tok, return_attn=False):
        X = self.emb(tok)
        Y, A = self.att(X, return_attn=True)
        h = (X + Y)[:, -1]
        o = self.out(h)
        return (o, A) if return_attn else o


class BagModel(nn.Module):
    """Baseline: embeddinglarning o'rtachasi (tartibsiz) + MLP. Juftliklarni bog'lay olmaydi."""

    def __init__(self, D=32, n_vals=8):
        super().__init__()
        self.emb = Embed(D)
        self.q = nn.Embedding(16, D)
        self.mlp = nn.Sequential(nn.Linear(2 * D, 64), nn.ReLU(), nn.Linear(64, n_vals))

    def forward(self, tok):
        X = self.emb(tok)[:, :-1].mean(1)             # faqat juftliklar o'rtachasi
        return self.mlp(torch.cat([X, self.q(tok[0][:, -1])], dim=-1))


def train(model, Xtr, ytr, Xte, yte, epochs=60, lr=3e-3, bs=256, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(ytr)
    hist = {"loss": [], "test_acc": []}
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            out = model((Xtr[0][idx], Xtr[1][idx]))
            loss = nn.functional.cross_entropy(out, ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        hist["loss"].append(tot / n)
        with torch.no_grad():
            acc = (model(Xte).argmax(1) == yte).float().mean().item()
        hist["test_acc"].append(acc)
    return hist
