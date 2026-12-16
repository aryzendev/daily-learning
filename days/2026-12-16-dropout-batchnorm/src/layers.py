"""Dropout va Batch Normalization — NumPy'da noldan (forward + qo'lda backward).
Har bir qatlam: forward(x), backward(dout) -> dx; parametrlari bo'lsa .params va .grads ro'yxatlari bor.
Konventsiyalar PyTorch'ga mos (nn.BatchNorm1d, nn.Dropout), shuning uchun natijalarni bevosita solishtirish mumkin.
"""
import numpy as np


class Linear:
    def __init__(self, n_in, n_out, rng):
        self.W = rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))  # He initsializatsiyasi
        self.b = np.zeros(n_out)
        self.params, self.grads = [self.W, self.b], [np.zeros_like(self.W), np.zeros_like(self.b)]

    def forward(self, x, train=True):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.grads[0][...] = self.x.T @ dout
        self.grads[1][...] = dout.sum(0)
        return dout @ self.W.T


class ReLU:
    params, grads = [], []

    def forward(self, x, train=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class Dropout:
    """Teskari (inverted) dropout: o'qitishda neyronlarni p ehtimol bilan o'chiradi va
    qolganlarini 1/(1-p) ga ko'paytiradi, shunda E[chiqish] = kirish. Test vaqtida hech narsa qilmaydi."""
    params, grads = [], []

    def __init__(self, p, rng):
        self.p, self.rng = p, rng

    def forward(self, x, train=True):
        if not train or self.p == 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.p) / (1 - self.p)
        return x * self.mask

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask


class BatchNorm1d:
    """Batch normalizatsiya. O'qitishda batch statistikasi, testda yugurma (running) o'rtacha/dispersiya."""

    def __init__(self, n, eps=1e-5, momentum=0.1):
        self.gamma, self.beta = np.ones(n), np.zeros(n)
        self.params, self.grads = [self.gamma, self.beta], [np.zeros(n), np.zeros(n)]
        self.eps, self.mom = eps, momentum
        self.running_mean, self.running_var = np.zeros(n), np.ones(n)

    def forward(self, x, train=True):
        if train:
            mu, var = x.mean(0), x.var(0)  # var — yo'nalishsiz emas (1/N), PyTorch normallashtirishda ham shunday
            n = len(x)
            self.running_mean = (1 - self.mom) * self.running_mean + self.mom * mu
            # yugurma dispersiyada PyTorch yo'nalishsiz (n/(n-1)) baho saqlaydi
            self.running_var = (1 - self.mom) * self.running_var + self.mom * var * n / max(n - 1, 1)
        else:
            mu, var = self.running_mean, self.running_var
        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.xhat = (x - mu) * self.inv_std
        self.train = train
        return self.gamma * self.xhat + self.beta

    def backward(self, dout):
        self.grads[0][...] = (dout * self.xhat).sum(0)
        self.grads[1][...] = dout.sum(0)
        dxhat = dout * self.gamma
        if not self.train:
            return dxhat * self.inv_std
        n = len(dout)
        # zanjir qoidasi: mu va var ham x ga bog'liq, shuning uchun ikkita qo'shimcha had
        return self.inv_std / n * (n * dxhat - dxhat.sum(0) - self.xhat * (dxhat * self.xhat).sum(0))


class Net:
    """Qatlamlar ketma-ketligi + softmax kross-entropiya."""

    def __init__(self, layers):
        self.layers = layers

    @property
    def params(self):
        return [p for l in self.layers for p in l.params]

    @property
    def grads(self):
        return [g for l in self.layers for g in l.grads]

    def forward(self, x, train=True):
        for l in self.layers:
            x = l.forward(x, train)
        return x

    def loss_and_backward(self, x, y):
        logits = self.forward(x, train=True)
        z = logits - logits.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        n = len(y)
        loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
        d = p
        d[np.arange(n), y] -= 1
        d /= n
        for l in reversed(self.layers):
            d = l.backward(d)
        return loss

    def evaluate(self, x, y):
        logits = self.forward(x, train=False)
        z = logits - logits.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        loss = (lse - z[np.arange(len(y)), y]).mean()
        return loss, (logits.argmax(1) == y).mean()


def build_mlp(sizes, p_drop=0.0, bn=False, seed=0):
    """Linear -> [BN] -> ReLU -> [Dropout] bloklari, oxirida Linear."""
    rng = np.random.default_rng(seed)
    layers = []
    for i, o in zip(sizes[:-2], sizes[1:-1]):
        layers.append(Linear(i, o, rng))
        if bn:
            layers.append(BatchNorm1d(o))
        layers.append(ReLU())
        if p_drop > 0:
            layers.append(Dropout(p_drop, rng))
    layers.append(Linear(sizes[-2], sizes[-1], rng))
    return Net(layers)


class SGD:
    def __init__(self, lr, mu=0.9):
        self.lr, self.mu, self.v = lr, mu, None

    def step(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.v):
            v *= self.mu
            v += g
            p -= self.lr * v


class Adam:
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t, self.m, self.v = lr, b1, b2, eps, 0, None, None

    def step(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            mh, vh = m / (1 - self.b1 ** self.t), v / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


def train(net, opt, Xtr, ytr, Xte, yte, epochs, bs=32, seed=0):
    """Mini-batch o'qitish; har epoxada train/test loss va aniqlikni (eval rejimida) qaytaradi."""
    rng = np.random.default_rng(seed)
    hist = {"tr_loss": [], "te_loss": [], "tr_acc": [], "te_acc": []}
    for _ in range(epochs):
        idx = rng.permutation(len(Xtr))
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            if len(b) < 2:  # BN uchun batch kamida 2 ta bo'lsin
                continue
            net.loss_and_backward(Xtr[b], ytr[b])
            opt.step(net.params, net.grads)
        l, a = net.evaluate(Xtr, ytr)
        lt, at = net.evaluate(Xte, yte)
        for k, v in zip(hist, (l, lt, a, at)):
            hist[k].append(float(v))
    return hist
