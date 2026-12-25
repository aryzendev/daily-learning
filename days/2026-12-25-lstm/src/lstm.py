"""RNN va LSTM — NumPy'da noldan (forward + vaqt bo'yicha backprop, BPTT).

Shakllar: X (B, T, D) -> barcha yashirin holatlar H (B, T, H).
Darvoza tartibi PyTorch bilan bir xil: i (kirish), f (unutish), g (nomzod), o (chiqish).
"""
import numpy as np


def sigmoid(x):
    # barqaror sigmoid: katta manfiy x da exp overflow bermasin
    return np.where(x >= 0, 1 / (1 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1 + np.exp(-np.abs(x))))


class LSTM:
    def __init__(self, D, H, seed=0, forget_bias=1.0):
        rng = np.random.default_rng(seed)
        k = 1 / np.sqrt(H)
        self.D, self.H = D, H
        self.Wx = rng.uniform(-k, k, (D, 4 * H))
        self.Wh = rng.uniform(-k, k, (H, 4 * H))
        self.b = np.zeros(4 * H)
        self.b[H:2 * H] = forget_bias          # unutish darvozasi boshida "ochiq" (eslab qolish)
        self.params = {"Wx": self.Wx, "Wh": self.Wh, "b": self.b}

    def forward(self, X):
        B, T, _ = X.shape
        H = self.H
        h = np.zeros((B, H)); c = np.zeros((B, H))
        self.cache = []
        Hs = np.zeros((B, T, H))
        for t in range(T):
            z = X[:, t] @ self.Wx + h @ self.Wh + self.b          # (B, 4H)
            i, f = sigmoid(z[:, :H]), sigmoid(z[:, H:2 * H])
            g, o = np.tanh(z[:, 2 * H:3 * H]), sigmoid(z[:, 3 * H:])
            c_new = f * c + i * g                                   # hujayra holati (xotira)
            tc = np.tanh(c_new)
            h_new = o * tc
            self.cache.append((X[:, t], h, c, i, f, g, o, tc))
            h, c = h_new, c_new
            Hs[:, t] = h
        self.Hs = Hs
        return Hs

    def backward(self, dHs):
        """dHs (B, T, H): yo'qotishning har bir h_t bo'yicha hosilasi (to'g'ridan-to'g'ri qismi).
        Qaytaradi: dX, grads, va har qadamda umumiy dL/dh_t normasi (gradient oqimini kuzatish uchun)."""
        B, T, H = dHs.shape
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        dX = np.zeros((B, T, self.D))
        dh_next = np.zeros((B, H)); dc_next = np.zeros((B, H))
        flow = np.zeros(T)
        for t in reversed(range(T)):
            x, h_prev, c_prev, i, f, g, o, tc = self.cache[t]
            dh = dHs[:, t] + dh_next
            flow[t] = np.sqrt((dh ** 2).sum(1)).mean()
            do = dh * tc
            dc = dh * o * (1 - tc ** 2) + dc_next
            di, df, dg = dc * g, dc * c_prev, dc * i
            dc_next = dc * f
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f), dg * (1 - g ** 2), do * o * (1 - o)], axis=1)
            grads["Wx"] += x.T @ dz
            grads["Wh"] += h_prev.T @ dz
            grads["b"] += dz.sum(0)
            dX[:, t] = dz @ self.Wx.T
            dh_next = dz @ self.Wh.T
        return dX, grads, flow


class RNN:
    """Oddiy (vanilla) RNN: h_t = tanh(x_t Wx + h_{t-1} Wh + b)."""

    def __init__(self, D, H, seed=0):
        rng = np.random.default_rng(seed)
        k = 1 / np.sqrt(H)
        self.D, self.H = D, H
        self.Wx = rng.uniform(-k, k, (D, H))
        self.Wh = rng.uniform(-k, k, (H, H))
        self.b = np.zeros(H)
        self.params = {"Wx": self.Wx, "Wh": self.Wh, "b": self.b}

    def forward(self, X):
        B, T, _ = X.shape
        h = np.zeros((B, self.H)); Hs = np.zeros((B, T, self.H)); self.cache = []
        for t in range(T):
            h_new = np.tanh(X[:, t] @ self.Wx + h @ self.Wh + self.b)
            self.cache.append((X[:, t], h, h_new))
            h = h_new; Hs[:, t] = h
        return Hs

    def backward(self, dHs):
        B, T, H = dHs.shape
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        dX = np.zeros((B, T, self.D)); dh_next = np.zeros((B, H)); flow = np.zeros(T)
        for t in reversed(range(T)):
            x, h_prev, h = self.cache[t]
            dh = dHs[:, t] + dh_next
            flow[t] = np.sqrt((dh ** 2).sum(1)).mean()
            dz = dh * (1 - h ** 2)
            grads["Wx"] += x.T @ dz; grads["Wh"] += h_prev.T @ dz; grads["b"] += dz.sum(0)
            dX[:, t] = dz @ self.Wx.T
            dh_next = dz @ self.Wh.T
        return dX, grads, flow
