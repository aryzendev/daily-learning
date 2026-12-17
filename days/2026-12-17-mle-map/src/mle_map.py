"""MLE va MAP: yo'qotish funksiyalari ehtimollikdan qanday chiqadi.

Hammasi NumPy'da noldan:
  * Beta-Bernulli (tanga) — yopiq shakldagi MLE va MAP
  * Gauss shovqini + chiziqli model: MLE = OLS, MAP (Gauss prior) = Ridge
  * Laplas prior: MAP = Lasso (ISTA bilan)
  * Bernulli + sigmoid: MLE = kross-entropiya, MAP (Gauss prior) = L2 logistik regressiya
"""
import numpy as np


# ---------- 1. Tanga: Beta-Bernulli ----------
def tanga_mle(k, n):
    """Likelihood L(p) = p^k (1-p)^(n-k) ni maksimallashtiruvchi p = k/n."""
    return k / n


def tanga_map(k, n, a, b):
    """Beta(a,b) prior bilan posterior Beta(a+k, b+n-k); moda = (a+k-1)/(a+b+n-2)."""
    return (a + k - 1) / (a + b + n - 2)


def tanga_log_posterior(p, k, n, a, b):
    """Normallashtirilmagan log-posterior (grafik uchun)."""
    return (k + a - 1) * np.log(p) + (n - k + b - 1) * np.log(1 - p)


# ---------- 2. Gauss likelihood: OLS va Ridge ----------
def gauss_nll(w, X, y, sigma2=1.0):
    """Manfiy log-likelihood: n/2 log(2*pi*s2) + SSE/(2 s2)."""
    r = y - X @ w
    n = len(y)
    return 0.5 * n * np.log(2 * np.pi * sigma2) + (r @ r) / (2 * sigma2)


def mle_chiziqli(X, y):
    """Normal tenglama: w = (X'X)^-1 X'y (Gauss MLE)."""
    return np.linalg.solve(X.T @ X, X.T @ y)


def map_gauss_prior(X, y, sigma2, tau2):
    """w ~ N(0, tau2 I) prior. MAP = Ridge, lambda = sigma2/tau2."""
    lam = sigma2 / tau2
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)


def gd_minimize(grad, w0, lr, steps):
    """Oddiy gradient tushish (gradient descent) — NLL'ni to'g'ridan-to'g'ri minimallashtirish uchun."""
    w = w0.copy()
    for _ in range(steps):
        w -= lr * grad(w)
    return w


# ---------- 3. Laplas prior: Lasso ----------
def soft_threshold(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def lasso_ista(X, y, alpha, steps=5000):
    """min 1/(2n)||y-Xw||^2 + alpha ||w||_1  (sklearn Lasso bilan bir xil maqsad)."""
    n = len(y)
    L = np.linalg.eigvalsh(X.T @ X / n).max()  # Lipschits konstantasi
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        g = X.T @ (X @ w - y) / n
        w = soft_threshold(w - g / L, alpha / L)
    return w


def laplace_alpha(sigma2, b, n):
    """Gauss shovqin (s2) + Laplas prior (masshtab b) -> sklearn alpha = s2/(n b)."""
    return sigma2 / (n * b)


# ---------- 4. Bernulli + sigmoid: kross-entropiya ----------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def bernoulli_nll(w, X, y):
    """Kross-entropiya (jami): -sum [y log p + (1-y) log(1-p)], barqaror shaklda."""
    z = X @ w
    return np.sum(np.logaddexp(0, z) - y * z)


def logreg_map(X, y, tau2=np.inf, steps=3000, lr=None):
    """Gauss prior (dispersiya tau2) bilan MAP logistik regressiya. tau2=inf -> MLE.
    Maqsad: sum NLL + ||w||^2 / (2 tau2). Bias ustuni X ichida bo'lsa ham jazolanadi (sodda variant)."""
    n, d = X.shape
    reg = 0.0 if np.isinf(tau2) else 1.0 / tau2
    if lr is None:
        lr = 1.0 / (0.25 * np.linalg.eigvalsh(X.T @ X).max() + reg)  # 1/L: L = sigmoid gessiani yuqori chegarasi
    w = np.zeros(d)
    for _ in range(steps):
        g = X.T @ (sigmoid(X @ w) - y) + reg * w
        w -= lr * g
    return w
