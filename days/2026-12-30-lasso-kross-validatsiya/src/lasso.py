"""Lasso / Elastic Net koordinata tushishi (coordinate descent) va K-fold kross-validatsiya, NumPy'da noldan.

Maqsad funksiyasi (scikit-learn bilan bir xil):
    (1/2n) * ||y - Xw - b||^2 + alpha * ( l1_ratio*||w||_1 + 0.5*(1-l1_ratio)*||w||_2^2 )
"""
import numpy as np


def soft_threshold(z, g):
    """Yumshoq bo'sag'a (soft-thresholding): S(z, g) = sign(z) * max(|z| - g, 0)."""
    return np.sign(z) * np.maximum(np.abs(z) - g, 0.0)


class ElasticNetCD:
    def __init__(self, alpha=1.0, l1_ratio=1.0, max_iter=5000, tol=1e-10):
        self.alpha, self.l1_ratio, self.max_iter, self.tol = alpha, l1_ratio, max_iter, tol
        self.coef_ = None
        self.intercept_ = 0.0
        self.n_iter_ = 0

    def fit(self, X, y, w0=None):
        n, p = X.shape
        # Intercept: markazlashtirish orqali (b = mean(y) - mean(X) @ w)
        xm, ym = X.mean(0), y.mean()
        Xc, yc = X - xm, y - ym
        w = np.zeros(p) if w0 is None else w0.copy()
        col_sq = (Xc ** 2).sum(0) / n           # (1/n) * ||x_j||^2
        l1, l2 = self.alpha * self.l1_ratio, self.alpha * (1 - self.l1_ratio)
        r = yc - Xc @ w                          # qoldiq (residual)
        for it in range(self.max_iter):
            max_dw = 0.0
            for j in range(p):
                if col_sq[j] == 0:
                    continue
                wj_old = w[j]
                # rho_j: j-koordinata hissasini qo'shib olgandagi qisman korrelyatsiya
                rho = Xc[:, j] @ r / n + col_sq[j] * wj_old
                wj_new = soft_threshold(rho, l1) / (col_sq[j] + l2)
                if wj_new != wj_old:
                    r -= Xc[:, j] * (wj_new - wj_old)   # qoldiqni O(n) da yangilash
                    w[j] = wj_new
                    max_dw = max(max_dw, abs(wj_new - wj_old))
            if max_dw < self.tol:
                break
        self.n_iter_ = it + 1
        self.coef_ = w
        self.intercept_ = ym - xm @ w
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


def alpha_max(X, y, l1_ratio=1.0):
    """Eng kichik alpha, shundan boshlab barcha koeffitsientlar nolga teng."""
    Xc, yc = X - X.mean(0), y - y.mean()
    return np.max(np.abs(Xc.T @ yc)) / (len(y) * l1_ratio)


def make_alphas(X, y, l1_ratio=1.0, n_alphas=50, eps=1e-3):
    amax = alpha_max(X, y, l1_ratio)
    return np.logspace(np.log10(amax), np.log10(amax * eps), n_alphas)


def lasso_path(X, y, alphas, l1_ratio=1.0, **kw):
    """Yo'l (path): katta alpha'dan kichikka, har safar oldingi yechimdan boshlab (warm start)."""
    coefs, ints = [], []
    w = None
    for a in alphas:
        m = ElasticNetCD(a, l1_ratio, **kw).fit(X, y, w0=w)
        w = m.coef_
        coefs.append(w.copy()); ints.append(m.intercept_)
    return np.array(coefs), np.array(ints)


def kfold_indices(n, k, seed=0):
    """Tasodifiy K bo'lakka bo'lish: har bir namuna aynan bitta validatsiya bo'lagida."""
    idx = np.random.default_rng(seed).permutation(n)
    return np.array_split(idx, k)


def standardize_fit(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    return mu, sd


def cv_path(X, y, alphas, l1_ratio=1.0, k=5, seed=0):
    """Har alpha uchun K-fold MSE. Standartlash HAR BO'LAK ichida, faqat o'quv qismidan hisoblanadi
    (ma'lumot sizib chiqishining (data leakage) oldini olish uchun)."""
    folds = kfold_indices(len(y), k, seed)
    errs = np.zeros((k, len(alphas)))
    for i, val in enumerate(folds):
        tr = np.setdiff1d(np.arange(len(y)), val)
        mu, sd = standardize_fit(X[tr])
        Xtr, Xva = (X[tr] - mu) / sd, (X[val] - mu) / sd
        coefs, ints = lasso_path(Xtr, y[tr], alphas, l1_ratio)
        pred = Xva @ coefs.T + ints            # (n_val, n_alphas)
        errs[i] = ((y[val][:, None] - pred) ** 2).mean(0)
    return errs


def select_alpha(alphas, errs):
    """alpha_min (eng kichik CV xato) va 1-SE qoidasi (xatosi min+SE dan oshmaydigan eng sodda model)."""
    mean = errs.mean(0)
    se = errs.std(0, ddof=1) / np.sqrt(errs.shape[0])
    imin = int(np.argmin(mean))
    thr = mean[imin] + se[imin]
    i1se = int(np.where(mean <= thr)[0].min())   # alphas kamayish tartibida: birinchisi eng katta alpha
    return imin, i1se
