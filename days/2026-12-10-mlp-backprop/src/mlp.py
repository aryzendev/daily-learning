"""NumPy'da noldan MLP va backpropagation (orqaga tarqatish).

Arxitektura: kirish -> [Linear -> ReLU] x (L-1) -> Linear -> softmax
Yo'qotish: kross-entropiya (cross-entropy).
"""
import numpy as np


def softmax(z):
    # Barqarorlik uchun har qator maksimumini ayiramiz
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, sizes, seed=0):
        """sizes: masalan [64, 32, 10]. He initsializatsiyasi (ReLU uchun mos)."""
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, X):
        """To'g'ri o'tish. Backward uchun oraliq qiymatlarni saqlaydi."""
        self.cache = [X]            # a0 = X
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            last = i == len(self.W) - 1
            a = z if last else np.maximum(0, z)   # oxirgi qatlamda ReLU yo'q
            self.cache.append(a if not last else z)
        return softmax(z)

    def loss(self, X, y):
        p = self.forward(X)
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

    def backward(self, y):
        """Zanjir qoidasi bilan gradientlar. forward() dan keyin chaqiriladi."""
        n = len(y)
        L = len(self.W)
        z_last = self.cache[-1]
        delta = softmax(z_last)
        delta[np.arange(n), y] -= 1      # dL/dz = (p - onehot)/n
        delta /= n
        gW, gb = [None] * L, [None] * L
        for i in reversed(range(L)):
            a_prev = self.cache[i]
            gW[i] = a_prev.T @ delta
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (self.cache[i] > 0)  # ReLU hosilasi
        return gW, gb

    def step(self, gW, gb, lr):
        for i in range(len(self.W)):
            self.W[i] -= lr * gW[i]
            self.b[i] -= lr * gb[i]

    def predict(self, X):
        return self.forward(X).argmax(axis=1)

    def fit(self, X, y, epochs=60, lr=0.1, batch=64, seed=0, Xv=None, yv=None):
        rng = np.random.default_rng(seed)
        hist = {"loss": [], "val_acc": []}
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                j = idx[s:s + batch]
                self.forward(X[j])
                gW, gb = self.backward(y[j])
                self.step(gW, gb, lr)
            hist["loss"].append(self.loss(X, y))
            if Xv is not None:
                hist["val_acc"].append((self.predict(Xv) == yv).mean())
        return hist
