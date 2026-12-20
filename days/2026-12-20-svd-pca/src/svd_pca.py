"""SVD va PCA — chiziqli algebra asosi, NumPy'da noldan.

Asosiy g'oya: har qanday A (n x d) matritsa A = U diag(S) Vt ko'rinishida yoziladi.
PCA — markazlashtirilgan ma'lumotning SVD'sidan boshqa narsa emas.
"""
import numpy as np


def svd_eigh(A):
    """SVD'ni AᵀA ning xos vektorlari (eigh) orqali hisoblash.

    AᵀA = V S² Vᵀ  =>  V — xos vektorlar, S = sqrt(xos qiymatlar), U = A V / S.
    """
    evals, V = np.linalg.eigh(A.T @ A)          # o'sish tartibida
    order = np.argsort(evals)[::-1]             # kamayish tartibiga o'tkazamiz
    evals, V = evals[order], V[:, order]
    S = np.sqrt(np.clip(evals, 0.0, None))      # raqamli xato tufayli manfiy bo'lib qolmasin
    # AᵀA kvadratga ko'tarilgani uchun aniqlik ~sqrt(eps)*S[0]: shuning uchun chegara 1e-8
    r = int(np.sum(S > 1e-8 * S[0]))            # rank
    U = A @ V[:, :r] / S[:r]
    return U, S[:r], V[:, :r].T


def power_iteration_svd(A, k, n_iter=500, seed=0):
    """Birinchi k ta singulyar uchlikni quvvat usuli (power iteration) + deflyatsiya bilan topish."""
    rng = np.random.default_rng(seed)
    R = A.astype(float).copy()
    U, S, Vt = [], [], []
    for _ in range(k):
        v = rng.normal(size=R.shape[1])
        v /= np.linalg.norm(v)
        for _ in range(n_iter):
            v = R.T @ (R @ v)                   # AᵀA ni qayta-qayta qo'llaymiz
            v /= np.linalg.norm(v)
        s = np.linalg.norm(R @ v)
        u = R @ v / s
        U.append(u); S.append(s); Vt.append(v)
        R = R - s * np.outer(u, v)              # deflyatsiya: topilgan komponentani ayiramiz
    return np.array(U).T, np.array(S), np.array(Vt)


def low_rank(U, S, Vt, k):
    """Eng yaxshi rank-k yaqinlashuv (Eckart–Young teoremasi)."""
    return (U[:, :k] * S[:k]) @ Vt[:k]


def pinv_solve(A, y, tol=1e-10):
    """Eng kichik kvadratlar yechimi w = A⁺ y, pseudo-teskari SVD orqali."""
    U, S, Vt = svd_eigh(A)
    return Vt.T @ ((U.T @ y) / S)


class PCA:
    """PCA: markazlashtirilgan X ning SVD'si orqali."""

    def __init__(self, n_components):
        self.k = n_components

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        # belgi aniqligi: har bir komponentda eng katta |qiymat| musbat bo'lsin
        signs = np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(axis=1)])
        Vt = Vt * signs[:, None]
        n = X.shape[0]
        self.components_ = Vt[:self.k]
        self.all_variance_ = S ** 2 / (n - 1)           # xos qiymatlar = dispersiyalar
        self.explained_variance_ = self.all_variance_[:self.k]
        self.explained_variance_ratio_ = self.explained_variance_ / self.all_variance_.sum()
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_
