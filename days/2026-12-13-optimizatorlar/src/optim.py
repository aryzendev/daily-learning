"""Optimizatorlar NumPy'da noldan. Hammasi bitta interfeys:
    opt.step(params, grads)  -- params ro'yxatidagi massivlarni joyida (in-place) yangilaydi.
Formulalar PyTorch (torch.optim) konventsiyasiga mos, shuning uchun natijalarni bevosita solishtirish mumkin.
"""
import numpy as np


class Optimizer:
    def __init__(self, lr):
        self.lr = lr
        self.t = 0  # qadam hisoblagichi

    def step(self, params, grads):
        self.t += 1
        self._update(params, grads)


class SGD(Optimizer):
    """Oddiy gradient tushish: w <- w - lr * g"""
    def _update(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g


class Momentum(Optimizer):
    """Impuls (momentum): v <- mu*v + g ; w <- w - lr*v.  nesterov=True bo'lsa g + mu*v ishlatiladi."""
    def __init__(self, lr, mu=0.9, nesterov=False):
        super().__init__(lr)
        self.mu, self.nesterov, self.v = mu, nesterov, None

    def _update(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.v):
            v *= self.mu
            v += g
            d = g + self.mu * v if self.nesterov else v
            p -= self.lr * d


class RMSProp(Optimizer):
    """s <- a*s + (1-a)*g^2 ; w <- w - lr * g / (sqrt(s) + eps)"""
    def __init__(self, lr, alpha=0.99, eps=1e-8):
        super().__init__(lr)
        self.alpha, self.eps, self.s = alpha, eps, None

    def _update(self, params, grads):
        if self.s is None:
            self.s = [np.zeros_like(p) for p in params]
        for p, g, s in zip(params, grads, self.s):
            s *= self.alpha
            s += (1 - self.alpha) * g * g
            p -= self.lr * g / (np.sqrt(s) + self.eps)


class Adam(Optimizer):
    """Adam: birinchi (m) va ikkinchi (v) moment + bias-tuzatish."""
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        super().__init__(lr)
        self.b1, self.b2, self.eps, self.m, self.v = b1, b2, eps, None, None

    def _update(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        c1 = 1 - self.b1 ** self.t   # bias-tuzatish koeffitsiyentlari
        c2 = 1 - self.b2 ** self.t
        for p, g, m, v in zip(params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)
