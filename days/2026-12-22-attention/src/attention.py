"""Scaled dot-product attention va multi-head self-attention — NumPy'da noldan.

Hamma narsa (forward + backward) qo'lda yozilgan; autograd ishlatilmaydi.
Shakllar: B — batch, T — ketma-ketlik uzunligi, D — model o'lchami,
H — bosh (head) soni, dh = D // H.
"""
import numpy as np


def softmax(x, axis=-1):
    """Barqaror softmax: maksimumni ayirib tashlaymiz (overflow bo'lmasligi uchun)."""
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(T):
    """True — ko'rish MUMKIN EMAS bo'lgan joylar (kelajak tokenlari)."""
    return np.triu(np.ones((T, T), dtype=bool), k=1)


def sdpa_forward(Q, K, V, mask=None):
    """softmax(Q K^T / sqrt(dk)) V.  Q,K,V: (..., T, dk).  mask: (T,T) bool, True = yopiq."""
    dk = Q.shape[-1]
    S = Q @ np.swapaxes(K, -1, -2) / np.sqrt(dk)      # (..., T, T) o'xshashlik ballari
    if mask is not None:
        S = np.where(mask, -1e30, S)                  # yopiq joylar softmax'dan keyin 0 bo'ladi
    A = softmax(S, axis=-1)                           # diqqat vaznlari, har qator yig'indisi = 1
    O = A @ V
    return O, A, (Q, K, V, A)


def sdpa_backward(dO, cache):
    """Zanjir qoidasi: O = A V,  A = softmax(S),  S = Q K^T / sqrt(dk)."""
    Q, K, V, A = cache
    dk = Q.shape[-1]
    dV = np.swapaxes(A, -1, -2) @ dO
    dA = dO @ np.swapaxes(V, -1, -2)
    # softmax Yakobiani: dS = A * (dA - sum(dA * A))  (qator bo'yicha)
    dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
    dS = dS / np.sqrt(dk)                             # maska joylarida A=0 => dS=0
    dQ = dS @ K
    dK = np.swapaxes(dS, -1, -2) @ Q
    return dQ, dK, dV


class MultiHeadSelfAttention:
    """Y = Concat(head_1..head_H) Wo,  head_i = SDPA(X Wq_i, X Wk_i, X Wv_i)."""

    def __init__(self, D, H, seed=0):
        assert D % H == 0
        self.D, self.H, self.dh = D, H, D // H
        rng = np.random.default_rng(seed)
        s = 1.0 / np.sqrt(D)
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(0, s, (D, D)) for _ in range(4))

    def _split(self, X):   # (B,T,D) -> (B,H,T,dh)
        B, T, _ = X.shape
        return X.reshape(B, T, self.H, self.dh).transpose(0, 2, 1, 3)

    def _merge(self, X):   # (B,H,T,dh) -> (B,T,D)
        B, _, T, _ = X.shape
        return X.transpose(0, 2, 1, 3).reshape(B, T, self.D)

    def forward(self, X, mask=None):
        Q, K, V = (self._split(X @ W) for W in (self.Wq, self.Wk, self.Wv))
        O, A, c = sdpa_forward(Q, K, V, mask)
        Om = self._merge(O)
        self.cache = (X, Om, c)
        self.attn = A
        return Om @ self.Wo

    def backward(self, dY):
        X, Om, c = self.cache
        dWo = np.einsum("btd,bte->de", Om, dY)
        dOm = dY @ self.Wo.T
        dQ, dK, dV = sdpa_backward(self._split(dOm), c)
        dQ, dK, dV = self._merge(dQ), self._merge(dK), self._merge(dV)
        grads = {
            "Wq": np.einsum("btd,bte->de", X, dQ),
            "Wk": np.einsum("btd,bte->de", X, dK),
            "Wv": np.einsum("btd,bte->de", X, dV),
            "Wo": dWo,
        }
        dX = dQ @ self.Wq.T + dK @ self.Wk.T + dV @ self.Wv.T
        return dX, grads
