"""Teskari rejimli avtomatik differensiallash (reverse-mode autodiff) NumPy'da noldan.

G'oya: har bir amal natijani hisoblaydi VA o'zining lokal hosilasini bilgan holda
"orqaga yurish" funksiyasini (_backward) eslab qoladi. Keyin zanjir qoidasi
(chain rule) bo'yicha gradientlar hisoblash grafigi (computational graph)
bo'ylab teskari tartibda yig'iladi.
"""
import numpy as np


def _unbroadcast(grad, shape):
    """Broadcasting orqali kengaygan gradientni asl shaklga qaytaradi (yig'ib)."""
    while grad.ndim > len(shape):          # qo'shilgan bosh o'qlarni yig'amiz
        grad = grad.sum(axis=0)
    for i, s in enumerate(shape):          # 1 ga teng o'qlar bo'yicha yig'amiz
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, requires_grad=False, _prev=(), _op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self._prev = _prev
        self._op = _op
        self._backward = lambda: None

    # ---------- yordamchi ----------
    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor({self.data!r}, op='{self._op}')"

    def _accum(self, g):
        """Gradientni yig'ish: bir tugun bir necha joyda ishlatilsa, hosilalar QO'SHILADI."""
        g = _unbroadcast(g, self.data.shape)
        self.grad = g.copy() if self.grad is None else self.grad + g

    @staticmethod
    def _wrap(x):
        return x if isinstance(x, Tensor) else Tensor(x)

    def _make(self, data, prev, op):
        rg = any(p.requires_grad for p in prev)
        return Tensor(data, requires_grad=rg, _prev=prev if rg else (), _op=op)

    # ---------- amallar ----------
    def __add__(self, o):
        o = self._wrap(o)
        out = self._make(self.data + o.data, (self, o), "+")

        def _b():
            if self.requires_grad: self._accum(out.grad)
            if o.requires_grad: o._accum(out.grad)
        out._backward = _b
        return out

    def __mul__(self, o):
        o = self._wrap(o)
        out = self._make(self.data * o.data, (self, o), "*")

        def _b():
            if self.requires_grad: self._accum(out.grad * o.data)
            if o.requires_grad: o._accum(out.grad * self.data)
        out._backward = _b
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, o):
        return self + (-self._wrap(o))

    def __rsub__(self, o):
        return self._wrap(o) + (-self)

    __radd__ = __add__
    __rmul__ = __mul__

    def __pow__(self, p):
        assert isinstance(p, (int, float)), "faqat son darajasi"
        out = self._make(self.data ** p, (self,), f"**{p}")

        def _b():
            self._accum(out.grad * p * self.data ** (p - 1))
        out._backward = _b
        return out

    def __truediv__(self, o):
        o = self._wrap(o)
        return self * (o ** -1.0)

    def __rtruediv__(self, o):
        return self._wrap(o) * (self ** -1.0)

    def __matmul__(self, o):
        o = self._wrap(o)
        out = self._make(self.data @ o.data, (self, o), "@")

        def _b():
            # C = A B  =>  dA = dC B^T,  dB = A^T dC
            if self.requires_grad: self._accum(out.grad @ o.data.T)
            if o.requires_grad: o._accum(self.data.T @ out.grad)
        out._backward = _b
        return out

    def sum(self, axis=None, keepdims=False):
        out = self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _b():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accum(np.broadcast_to(g, self.data.shape))
        out._backward = _b
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis, keepdims) * (1.0 / n)

    def exp(self):
        out = self._make(np.exp(self.data), (self,), "exp")

        def _b():
            self._accum(out.grad * out.data)
        out._backward = _b
        return out

    def log(self):
        out = self._make(np.log(self.data), (self,), "log")

        def _b():
            self._accum(out.grad / self.data)
        out._backward = _b
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = self._make(t, (self,), "tanh")

        def _b():
            self._accum(out.grad * (1.0 - t ** 2))
        out._backward = _b
        return out

    def relu(self):
        out = self._make(np.maximum(self.data, 0.0), (self,), "relu")

        def _b():
            self._accum(out.grad * (self.data > 0))
        out._backward = _b
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + np.exp(-self.data))
        out = self._make(s, (self,), "sigmoid")

        def _b():
            self._accum(out.grad * s * (1.0 - s))
        out._backward = _b
        return out

    def logsumexp(self, axis=-1, keepdims=True):
        """log Σ exp(x): maksimumni ayirib, sonli barqaror. Hosilasi = softmax."""
        m = self.data.max(axis=axis, keepdims=True)
        e = np.exp(self.data - m)
        s = e.sum(axis=axis, keepdims=True)
        val = m + np.log(s)
        out = self._make(val if keepdims else np.squeeze(val, axis=axis), (self,), "lse")

        def _b():
            g = out.grad if keepdims else np.expand_dims(out.grad, axis)
            self._accum(g * e / s)
        out._backward = _b
        return out

    def T(self):
        out = self._make(self.data.T, (self,), "T")

        def _b():
            self._accum(out.grad.T)
        out._backward = _b
        return out

    # ---------- teskari yurish ----------
    def backward(self):
        """Skalyar tugundan boshlab barcha requires_grad tugunlar uchun .grad ni to'ldiradi."""
        assert self.data.size == 1, "backward faqat skalyar uchun"
        topo, seen = [], set()

        def build(v):                       # topologik tartib (DFS, iterativ emas, lekin grafik kichik)
            if id(v) in seen:
                return
            seen.add(id(v))
            for p in v._prev:
                build(p)
            topo.append(v)
        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()


# ---------- yuqori darajali funksiyalar ----------
def cross_entropy(logits, y):
    """O'rtacha kross-entropiya: mean( logsumexp(z) - z[y] ). y — butun sinf indekslari."""
    n = logits.shape[0]
    onehot = np.zeros(logits.shape)
    onehot[np.arange(n), y] = 1.0
    picked = (logits * onehot).sum(axis=1)          # z_y
    return (logits.logsumexp(axis=1, keepdims=False) - picked).mean()


def numerical_grad(f, x, eps=1e-6):
    """Markaziy ayirma: (f(x+eps) - f(x-eps)) / 2eps — tekshiruv uchun."""
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps; fp = f(x)
        x[i] = old - eps; fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


class MLP:
    """Autograd ustidagi oddiy MLP (tanh yoki relu)."""

    def __init__(self, sizes, act="tanh", seed=0):
        rng = np.random.default_rng(seed)
        self.act = act
        self.params = []
        for i, o in zip(sizes[:-1], sizes[1:]):
            W = Tensor(rng.normal(0, np.sqrt(2.0 / (i + o)), (i, o)), requires_grad=True)
            b = Tensor(np.zeros((1, o)), requires_grad=True)
            self.params += [W, b]

    def __call__(self, x):
        h = x if isinstance(x, Tensor) else Tensor(x)
        L = len(self.params) // 2
        for k in range(L):
            h = h @ self.params[2 * k] + self.params[2 * k + 1]
            if k < L - 1:
                h = h.tanh() if self.act == "tanh" else h.relu()
        return h

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def sgd_step(self, lr):
        for p in self.params:
            p.data -= lr * p.grad
