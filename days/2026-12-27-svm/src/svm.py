"""SVM NumPy'da noldan.

1) Dual masala + SMO (ikkita koeffitsiyentni birdan yangilash, ikkinchi tartibli
   ishchi juft tanlash) — yadro (kernel) bilan ishlaydi.
2) Primal masala: hinge yo'qotish + L2, subgradient tushish (faqat chiziqli).
Belgilar: y in {-1,+1}, C - jarima koeffitsiyenti, alpha - dual o'zgaruvchilar.
"""
import numpy as np


# ---------- yadrolar (kernels) ----------
def linear_kernel(A, B):
    return A @ B.T


def rbf_kernel(A, B, gamma):
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0))


def make_kernel(kind, gamma=1.0):
    if kind == "linear":
        return linear_kernel
    if kind == "rbf":
        return lambda A, B: rbf_kernel(A, B, gamma)
    raise ValueError(kind)


# ---------- dual SVM (SMO) ----------
class SVC:
    def __init__(self, C=1.0, kernel="rbf", gamma=1.0, tol=1e-4, max_iter=100000):
        self.C, self.kernel, self.gamma, self.tol, self.max_iter = C, kernel, gamma, tol, max_iter

    def fit(self, X, y01):
        X = np.asarray(X, float)
        self.classes_ = np.unique(y01)
        assert len(self.classes_) == 2
        y = np.where(y01 == self.classes_[1], 1.0, -1.0)
        n, C = len(y), self.C
        self._k = make_kernel(self.kernel, self.gamma)
        K = self._k(X, X)
        Q = (y[:, None] * y[None, :]) * K
        alpha = np.zeros(n)
        G = -np.ones(n)              # G = Q alpha - 1  (dual yo'qotish gradienti)
        self.n_iter_ = 0
        for it in range(self.max_iter):
            # I_up: alpha ni y yo'nalishida oshirish mumkin; I_low: kamaytirish mumkin
            up = ((y == 1) & (alpha < C)) | ((y == -1) & (alpha > 0))
            low = ((y == 1) & (alpha > 0)) | ((y == -1) & (alpha < C))
            score = -y * G
            if not up.any() or not low.any():
                break
            i = np.where(up)[0][np.argmax(score[up])]
            m_up = score[i]
            M_low = score[low].min()
            if m_up - M_low < self.tol:   # KKT shartlari (tol aniqligida) bajarildi
                break
            # ikkinchi tartibli tanlov: eng katta kamayish -b^2/a
            cand = np.where(low & (score < m_up))[0]
            b = m_up - score[cand]
            a = np.maximum(K[i, i] + K[cand, cand] - 2 * K[i, cand], 1e-12)
            j = cand[np.argmax(b**2 / a)]
            bij = m_up - score[j]
            aij = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
            t = bij / aij                 # alpha_i += y_i t, alpha_j -= y_j t
            # quti cheklovi 0<=alpha<=C
            def tmax(al, s):              # al + s t in [0,C], t>=0
                return (C - al) / s if s > 0 else al / (-s)
            t = min(t, tmax(alpha[i], y[i]), tmax(alpha[j], -y[j]))
            di, dj = y[i] * t, -y[j] * t
            alpha[i] += di
            alpha[j] += dj
            G += Q[:, i] * di + Q[:, j] * dj
            self.n_iter_ += 1
        # bias: erkin (0<alpha<C) tayanch vektorlardan o'rtacha
        free = (alpha > 1e-8) & (alpha < C - 1e-8)
        if free.any():
            self.b_ = float(np.mean(-y[free] * G[free]))
        else:
            score = -y * G
            up = ((y == 1) & (alpha < C)) | ((y == -1) & (alpha > 0))
            low = ((y == 1) & (alpha > 0)) | ((y == -1) & (alpha < C))
            self.b_ = float((score[up].max() + score[low].min()) / 2)
        sv = alpha > 1e-8
        self.support_ = np.where(sv)[0]
        self.sv_X_, self.dual_coef_ = X[sv], (alpha * y)[sv]
        self.alpha_, self.y_signed_ = alpha, y
        self.dual_obj_ = float(0.5 * alpha @ Q @ alpha - alpha.sum())
        if self.kernel == "linear":
            self.coef_ = self.dual_coef_ @ self.sv_X_      # w = sum alpha_i y_i x_i
        return self

    def decision_function(self, X):
        return self._k(np.asarray(X, float), self.sv_X_) @ self.dual_coef_ + self.b_

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def score(self, X, y):
        return float((self.predict(X) == y).mean())


# ---------- primal chiziqli SVM (subgradient) ----------
def primal_objective(w, b, X, y, C):
    margins = 1 - y * (X @ w + b)
    return 0.5 * w @ w + C * np.maximum(margins, 0).sum()


def fit_primal_linear(X, y01, C=1.0, epochs=3000, lr0=None):
    """0.5||w||^2 + C sum max(0, 1 - y(w.x+b)) ni subgradient tushish bilan minimallashtiradi."""
    classes = np.unique(y01)
    y = np.where(y01 == classes[1], 1.0, -1.0)
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    best = (np.inf, w.copy(), b)
    hist = []
    lr0 = lr0 or 1.0 / (C * n + 1.0)
    for ep in range(1, epochs + 1):
        viol = y * (X @ w + b) < 1                 # marjin buzilgan nuqtalar
        gw = w - C * (y[viol, None] * X[viol]).sum(0)
        gb = -C * y[viol].sum()
        lr = lr0 / np.sqrt(ep)
        w -= lr * gw
        b -= lr * gb
        obj = primal_objective(w, b, X, y, C)
        hist.append(obj)
        if obj < best[0]:
            best = (obj, w.copy(), b)
    return best[1], best[2], np.array(hist), classes
