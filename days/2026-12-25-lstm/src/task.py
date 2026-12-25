"""Uzoq masofali xotira vazifasi + NumPy'da o'qitish (Adam)."""
import numpy as np
from lstm import LSTM, RNN


def make_data(n, T, V=4, seed=0):
    """Ketma-ketlik: birinchi token — "belgi" (0..V-1), qolgan T-1 tasi shovqin.
    Maqsad: oxirida birinchi tokenni topish. Tarmoq T qadam eslab qolishi kerak."""
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, V, size=(n, T))
    X = np.eye(V)[toks]
    return X, toks[:, 0]


def softmax_ce(logits, y):
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    d = p.copy(); d[np.arange(len(y)), y] -= 1
    return loss, d / len(y), p


class Adam:
    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads, clip=5.0):
        norm = np.sqrt(sum((g ** 2).sum() for g in grads.values()))
        s = min(1.0, clip / (norm + 1e-12))                      # gradient kesish (clipping)
        self.t += 1
        for k in self.p:
            g = grads[k] * s
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t); vh = self.v[k] / (1 - self.b2 ** self.t)
            self.p[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)   # joyida yangilanadi


class SeqClassifier:
    """RNN/LSTM -> oxirgi h_T -> chiziqli qatlam -> softmax."""

    def __init__(self, cell, V, seed=0):
        self.cell = cell
        rng = np.random.default_rng(seed + 100)
        self.Wo = rng.normal(0, 1 / np.sqrt(cell.H), (cell.H, V)); self.bo = np.zeros(V)
        self.params = dict(cell.params, Wo=self.Wo, bo=self.bo)

    def loss_grads(self, X, y):
        Hs = self.cell.forward(X)
        hT = Hs[:, -1]
        loss, dlog, p = softmax_ce(hT @ self.Wo + self.bo, y)
        dHs = np.zeros_like(Hs); dHs[:, -1] = dlog @ self.Wo.T      # yo'qotish faqat oxirgi holatga bog'liq
        _, g, flow = self.cell.backward(dHs)
        g["Wo"] = hT.T @ dlog; g["bo"] = dlog.sum(0)
        return loss, g, p, flow

    def predict(self, X):
        return (self.cell.forward(X)[:, -1] @ self.Wo + self.bo).argmax(1)


def train(model, T, steps=300, bs=64, lr=0.02, seed=0, V=4):
    opt = Adam(model.params, lr=lr)
    Xv, yv = make_data(1000, T, V, seed=999)
    hist = {"loss": [], "val_acc": []}
    for s in range(steps):
        X, y = make_data(bs, T, V, seed=seed * 100000 + s)
        loss, g, _, _ = model.loss_grads(X, y)
        opt.step(g)
        hist["loss"].append(loss)
        if s % 10 == 0 or s == steps - 1:
            hist["val_acc"].append((s, (model.predict(Xv) == yv).mean()))
    return hist
