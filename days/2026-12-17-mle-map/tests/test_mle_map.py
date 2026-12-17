import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import Lasso, LogisticRegression, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mle_map import *  # noqa


def regdata(seed=0, n=80, d=5, s=0.7):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, d))
    w = np.array([2.0, -1.0, 0.0, 0.0, 0.5])[:d]
    return X, X @ w + r.normal(scale=s, size=n), w


def test_tanga_mle_map_numerik_maksimum():
    k, n, a, b = 7, 10, 2.0, 2.0
    assert tanga_mle(k, n) == 0.7
    r = minimize_scalar(lambda p: -tanga_log_posterior(p, k, n, a, b), bounds=(1e-6, 1 - 1e-6), method="bounded")
    assert abs(r.x - tanga_map(k, n, a, b)) < 1e-4
    assert abs(tanga_map(k, n, 1, 1) - tanga_mle(k, n)) < 1e-12  # tekis prior -> MAP = MLE


def test_gauss_nll_gd_normal_tenglama_bilan_mos():
    X, y, _ = regdata()
    w_gd = gd_minimize(lambda w: -X.T @ (y - X @ w), np.zeros(5), lr=1 / np.linalg.eigvalsh(X.T @ X).max(), steps=3000)
    assert np.allclose(w_gd, mle_chiziqli(X, y), atol=1e-6)
    wo = mle_chiziqli(X, y)
    assert gauss_nll(wo, X, y) < gauss_nll(wo + 0.1, X, y)


def test_map_gauss_prior_sklearn_ridge_bilan_bir_xil():
    X, y, _ = regdata()
    s2, t2 = 0.5, 0.25
    w = map_gauss_prior(X, y, s2, t2)
    sk = Ridge(alpha=s2 / t2, fit_intercept=False).fit(X, y).coef_
    assert np.allclose(w, sk, atol=1e-8)
    assert np.linalg.norm(w) < np.linalg.norm(mle_chiziqli(X, y))  # prior koeffitsientlarni kichraytiradi


def test_laplace_prior_lasso_sklearn_bilan_mos_va_siyrak():
    X, y, _ = regdata(n=200)
    alpha = laplace_alpha(sigma2=0.5, b=0.5, n=200) * 20
    w = lasso_ista(X, y, alpha, steps=20000)
    sk = Lasso(alpha=alpha, fit_intercept=False, tol=1e-12, max_iter=100000).fit(X, y).coef_
    assert np.allclose(w, sk, atol=1e-4)
    assert np.sum(np.abs(w) < 1e-8) >= 1  # kamida bitta koeffitsient aniq nol


def test_bernoulli_nll_va_logreg_map_sklearn_bilan_mos():
    r = np.random.default_rng(3)
    X = r.normal(size=(300, 3))
    y = (r.random(300) < sigmoid(X @ np.array([1.5, -2.0, 0.5]))).astype(float)
    # NLL gradienti sonli gradient bilan mos
    w0 = r.normal(size=3)
    g = X.T @ (sigmoid(X @ w0) - y)
    num = np.array([(bernoulli_nll(w0 + 1e-6 * e, X, y) - bernoulli_nll(w0 - 1e-6 * e, X, y)) / 2e-6 for e in np.eye(3)])
    assert np.allclose(g, num, atol=1e-4)
    tau2 = 2.0  # sklearn: C = tau2
    w = logreg_map(X, y, tau2=tau2, steps=20000)
    sk = LogisticRegression(C=tau2, fit_intercept=False, tol=1e-12, max_iter=10000).fit(X, y).coef_[0]
    assert np.abs(X.T @ (sigmoid(X @ w) - y) + w / tau2).max() < 1e-6  # MAP nuqtasida gradient ~ 0
    assert np.allclose(w, sk, atol=1e-4)


def test_logreg_mle_nll_pasayadi_va_aniqlik_yuqori():
    r = np.random.default_rng(1)
    X = r.normal(size=(400, 2))
    y = (X @ np.array([2.0, -1.0]) + r.normal(scale=0.5, size=400) > 0).astype(float)
    w = logreg_map(X, y, steps=3000)
    assert bernoulli_nll(w, X, y) < bernoulli_nll(np.zeros(2), X, y)
    assert ((sigmoid(X @ w) > 0.5) == y).mean() > 0.9
