"""CNN qatlamlari NumPy'da noldan: Conv2d, ReLU, MaxPool2d, Flatten, Linear, Adam.
Barcha tensorlar (N, C, H, W) shaklida, float64."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class Conv2d:
    """Konvolyutsiya (aslida cross-correlation, PyTorch kabi). W: (F, C, k, k)."""

    def __init__(self, c_in, c_out, k=3, pad=1, rng=None):
        rng = rng or np.random.default_rng(0)
        self.k, self.pad = k, pad
        # He initsializatsiyasi: ReLU'dan oldingi dispersiyani saqlaydi
        self.W = rng.normal(0, np.sqrt(2.0 / (c_in * k * k)), (c_out, c_in, k, k))
        self.b = np.zeros(c_out)
        self.dW, self.db = np.zeros_like(self.W), np.zeros_like(self.b)

    def forward(self, x):
        p = self.pad
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        # patches: (N, C, Ho, Wo, k, k) — har bir chiqish piksel uchun k x k oyna
        self.patches = sliding_window_view(xp, (self.k, self.k), axis=(2, 3))
        self.x_shape = x.shape
        return np.einsum("nchwij,fcij->nfhw", self.patches, self.W) + self.b[None, :, None, None]

    def backward(self, dout):
        self.dW = np.einsum("nchwij,nfhw->fcij", self.patches, dout)
        self.db = dout.sum(axis=(0, 2, 3))
        n, c, h, w = self.x_shape
        p, k = self.pad, self.k
        dxp = np.zeros((n, c, h + 2 * p, w + 2 * p))
        ho, wo = dout.shape[2:]
        # har bir yadro pozitsiyasi (i, j) uchun gradientni tegishli joyga qo'shamiz
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + ho, j:j + wo] += np.einsum("nfhw,fc->nchw", dout, self.W[:, :, i, j])
        return dxp[:, :, p:p + h, p:p + w]

    params = property(lambda s: [s.W, s.b])
    grads = property(lambda s: [s.dW, s.db])


class ReLU:
    params, grads = [], []

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, d):
        return d * self.mask


class MaxPool2d:
    """2x2, stride 2. Maksimal element indeksini eslab qolamiz (teng bo'lsa — birinchisi, PyTorch kabi)."""
    params, grads = [], []

    def forward(self, x):
        n, c, h, w = x.shape
        self.shape = x.shape
        t = x.reshape(n, c, h // 2, 2, w // 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h // 2, w // 2, 4)
        self.arg = t.argmax(-1)
        return t.max(-1)

    def backward(self, d):
        n, c, h, w = self.shape
        t = np.zeros((n, c, h // 2, w // 2, 4))
        np.put_along_axis(t, self.arg[..., None], d[..., None], axis=-1)
        return t.reshape(n, c, h // 2, w // 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)


class Flatten:
    params, grads = [], []

    def forward(self, x):
        self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, d):
        return d.reshape(self.shape)


class Linear:
    def __init__(self, n_in, n_out, rng=None):
        rng = rng or np.random.default_rng(0)
        self.W = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out))
        self.b = np.zeros(n_out)
        self.dW, self.db = np.zeros_like(self.W), np.zeros_like(self.b)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, d):
        self.dW, self.db = self.x.T @ d, d.sum(0)
        return d @ self.W.T

    params = property(lambda s: [s.W, s.b])
    grads = property(lambda s: [s.dW, s.db])


def softmax_ce(logits, y):
    """Softmax + kross-entropiya: (loss, dlogits). Barqarorlik uchun maksimum ayiriladi."""
    z = logits - logits.max(1, keepdims=True)
    lse = np.log(np.exp(z).sum(1, keepdims=True))
    p = np.exp(z - lse)
    n = len(y)
    loss = -(z - lse)[np.arange(n), y].mean()  # log-softmax: log(0) xavfi yo'q
    d = p.copy()
    d[np.arange(n), y] -= 1
    return loss, d / n


class Net:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, d):
        for l in reversed(self.layers):
            d = l.backward(d)
        return d

    def params(self):
        return [p for l in self.layers for p in l.params]

    def grads(self):
        return [g for l in self.layers for g in l.grads]


class Adam:
    def __init__(self, params, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            mh, vh = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)  # joyida yangilash (layer ichidagi massivlar)


def build_cnn(seed=0, c1=8, c2=16):
    """8x8 kirish -> conv(c1)+ReLU+pool -> 4x4 -> conv(c2)+ReLU+pool -> 2x2 -> Linear(10)."""
    rng = np.random.default_rng(seed)
    return Net([Conv2d(1, c1, 3, 1, rng), ReLU(), MaxPool2d(),
                Conv2d(c1, c2, 3, 1, rng), ReLU(), MaxPool2d(),
                Flatten(), Linear(c2 * 2 * 2, 10, rng)])


def build_mlp(seed=0, hidden=64):
    rng = np.random.default_rng(seed)
    return Net([Flatten(), Linear(64, hidden, rng), ReLU(), Linear(hidden, 10, rng)])


def n_params(net):
    return int(sum(p.size for p in net.params()))


def train(net, Xtr, ytr, Xte, yte, epochs=30, bs=64, lr=5e-3, seed=0):
    rng = np.random.default_rng(seed)
    opt = Adam(net.params(), lr=lr)
    hist = {"loss": [], "tr_acc": [], "te_acc": []}
    for _ in range(epochs):
        idx = rng.permutation(len(Xtr))
        ls = []
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            loss, d = softmax_ce(net.forward(Xtr[b]), ytr[b])
            net.backward(d)
            opt.step(net.grads())
            ls.append(loss)
        hist["loss"].append(float(np.mean(ls)))
        hist["tr_acc"].append(accuracy(net, Xtr, ytr))
        hist["te_acc"].append(accuracy(net, Xte, yte))
    return hist


def predict(net, X):
    return net.forward(X).argmax(1)


def accuracy(net, X, y):
    return float((predict(net, X) == y).mean())
