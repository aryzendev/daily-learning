"""Kichik MLP (64-32-10) NumPy'da: forward + qo'lda backward. Optimizatorlarni sinash uchun poligon."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load(seed=0):
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8  # faqat train statistikasi (data leakage yo'q)
    return (Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte


def init_params(sizes=(64, 32, 10), seed=0):
    rng = np.random.default_rng(seed)
    ps = []
    for i, o in zip(sizes[:-1], sizes[1:]):
        ps += [rng.normal(0, np.sqrt(2 / i), (i, o)), np.zeros(o)]  # He initsializatsiyasi
    return ps


def loss_and_grads(params, X, y):
    W1, b1, W2, b2 = params
    z = X @ W1 + b1
    h = np.maximum(z, 0)
    logits = h @ W2 + b2
    logits = logits - logits.max(1, keepdims=True)  # sonli barqarorlik
    p = np.exp(logits)
    p /= p.sum(1, keepdims=True)
    n = len(y)
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    d = p.copy()
    d[np.arange(n), y] -= 1
    d /= n                                   # dL/dlogits
    gW2, gb2 = h.T @ d, d.sum(0)
    dh = d @ W2.T * (z > 0)                  # ReLU orqali
    gW1, gb1 = X.T @ dh, dh.sum(0)
    return loss, [gW1, gb1, gW2, gb2]


def accuracy(params, X, y):
    W1, b1, W2, b2 = params
    return float((((np.maximum(X @ W1 + b1, 0) @ W2 + b2).argmax(1)) == y).mean())


def train(opt, epochs=30, batch=64, seed=0, data=None):
    Xtr, ytr, Xte, yte = data or load()
    params = init_params(seed=seed)
    rng = np.random.default_rng(seed)
    hist = {"loss": [], "test_acc": []}
    for _ in range(epochs):
        idx = rng.permutation(len(Xtr))
        ls = []
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            l, g = loss_and_grads(params, Xtr[b], ytr[b])
            opt.step(params, g)
            ls.append(l)
        hist["loss"].append(float(np.mean(ls)))
        hist["test_acc"].append(accuracy(params, Xte, yte))
    return params, hist
