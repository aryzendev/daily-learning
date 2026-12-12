"""Logistik regressiya va klassifikatsiya metrikalari — NumPy'da noldan."""
import numpy as np


def sigmoid(z):
    """Son jihatdan barqaror sigmoid: 1 / (1 + e^-z)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])          # manfiy z uchun e^z kichik, overflow yo'q
    out[~pos] = ez / (1.0 + ez)
    return out


def standartlash(X_train, X_test):
    """Faqat train statistikasi bilan normallashtirish (data leakage'dan qochish)."""
    mu, sd = X_train.mean(0), X_train.std(0)
    sd[sd == 0] = 1.0
    return (X_train - mu) / sd, (X_test - mu) / sd


def loss(w, b, X, y, lam=0.0):
    """Binary cross-entropy (o'rtacha) + L2 jarimasi: (lam/2) * ||w||^2 (bias jarimalanmaydi)."""
    p = sigmoid(X @ w + b)
    eps = 1e-12
    bce = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    return bce + 0.5 * lam * np.sum(w ** 2)


def gradient(w, b, X, y, lam=0.0):
    """Gradient: dL/dw = X^T (p - y) / n + lam*w,  dL/db = mean(p - y)."""
    n = len(y)
    r = sigmoid(X @ w + b) - y
    return X.T @ r / n + lam * w, r.mean()


class LogisticRegressionGD:
    """Gradient tushish (gradient descent) bilan logistik regressiya."""

    def __init__(self, lr=0.5, n_iter=2000, lam=0.0):
        self.lr, self.n_iter, self.lam = lr, n_iter, lam

    def fit(self, X, y):
        self.w, self.b = np.zeros(X.shape[1]), 0.0
        self.tarix = []
        for _ in range(self.n_iter):
            gw, gb = gradient(self.w, self.b, X, y, self.lam)
            self.w -= self.lr * gw
            self.b -= self.lr * gb
            self.tarix.append(loss(self.w, self.b, X, y, self.lam))
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict_proba(self, X):
        return sigmoid(self.decision_function(X))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class LogisticRegressionNewton(LogisticRegressionGD):
    """Nyuton usuli (IRLS): w <- w - H^-1 g. Bir necha iteratsiyada yaqinlashadi."""

    def __init__(self, n_iter=15, lam=1e-6):
        super().__init__(lr=1.0, n_iter=n_iter, lam=lam)

    def fit(self, X, y):
        n, d = X.shape
        Xa = np.hstack([X, np.ones((n, 1))])
        theta = np.zeros(d + 1)
        reg = self.lam * np.eye(d + 1)
        reg[-1, -1] = 0.0                 # bias jarimalanmaydi
        self.tarix = []
        for _ in range(self.n_iter):
            p = sigmoid(Xa @ theta)
            g = Xa.T @ (p - y) / n + reg @ theta
            H = (Xa * (p * (1 - p))[:, None]).T @ Xa / n + reg
            theta -= np.linalg.solve(H, g)
            self.tarix.append(loss(theta[:-1], theta[-1], X, y, self.lam))
        self.w, self.b = theta[:-1], theta[-1]
        return self


# ---------------- Metrikalar ----------------
def confusion(y, yhat):
    """[[TN, FP], [FN, TP]]"""
    y, yhat = np.asarray(y), np.asarray(yhat)
    tp = int(np.sum((y == 1) & (yhat == 1)))
    tn = int(np.sum((y == 0) & (yhat == 0)))
    fp = int(np.sum((y == 0) & (yhat == 1)))
    fn = int(np.sum((y == 1) & (yhat == 0)))
    return np.array([[tn, fp], [fn, tp]])


def prf(y, yhat):
    """(accuracy, precision, recall, F1)"""
    (tn, fp), (fn, tp) = confusion(y, yhat)
    acc = (tp + tn) / (tp + tn + fp + fn)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return acc, prec, rec, f1


def roc_curve(y, score):
    """Har bir chegara (threshold) uchun (FPR, TPR)."""
    y, score = np.asarray(y), np.asarray(score)
    order = np.argsort(-score, kind="stable")
    y, score = y[order], score[order]
    tps, fps = np.cumsum(y == 1), np.cumsum(y == 0)
    # faqat score o'zgargan joylarni qoldiramiz (teng ballar uchun to'g'ri)
    idx = np.r_[np.where(np.diff(score))[0], len(y) - 1]
    tpr = np.r_[0, tps[idx] / tps[-1]]
    fpr = np.r_[0, fps[idx] / fps[-1]]
    return fpr, tpr


def auc_trapezoid(fpr, tpr):
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def roc_auc(y, score):
    """AUC = P(musbat namuna balli > manfiy namuna balli) (Mann-Whitney), teng ballar 1/2."""
    y, score = np.asarray(y), np.asarray(score)
    pos, neg = score[y == 1], score[y == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))
