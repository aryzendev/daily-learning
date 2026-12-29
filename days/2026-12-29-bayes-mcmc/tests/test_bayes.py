import sys
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal
from sklearn.linear_model import BayesianRidge, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bayes import *  # noqa


def data(seed=0, n=30, deg=3, s2=0.09):
    r = np.random.default_rng(seed)
    x = r.uniform(-1, 1, n)
    return poly_features(x, deg), np.sin(2 * x) + r.normal(scale=np.sqrt(s2), size=n)


def test_shakllar():
    X, y = data()
    m, S = posterior_gauss(X, y, 0.09, 4.0)
    assert X.shape == (30, 4) and m.shape == (4,) and S.shape == (4, 4)
    mean, var = predictive(X, m, S, 0.09)
    assert mean.shape == var.shape == (30,)
    assert np.allclose(S, S.T) and np.all(np.linalg.eigvalsh(S) > 0)


def test_posterior_o_rtacha_ridge_bilan_bir_xil_va_gradient_nol():
    X, y = data()
    s2, t2 = 0.09, 4.0
    m, S = posterior_gauss(X, y, s2, t2)
    sk = Ridge(alpha=s2 / t2, fit_intercept=False).fit(X, y).coef_
    assert np.allclose(m, sk, atol=1e-8)
    # MAP nuqtasida log-posterior gradienti nol
    grad = X.T @ (y - X @ m) / s2 - m / t2
    assert np.abs(grad).max() < 1e-8


def test_evidence_scipy_bilan_mos():
    X, y = data()
    s2, t2 = 0.09, 4.0
    ref = multivariate_normal(mean=np.zeros(len(y)), cov=s2 * np.eye(len(y)) + t2 * X @ X.T).logpdf(y)
    assert abs(log_evidence(X, y, s2, t2) - ref) < 1e-8


def test_prior_cheksiz_bolsa_ols_ga_yaqinlashadi():
    X, y = data()
    m, _ = posterior_gauss(X, y, 0.09, 1e8)
    assert np.allclose(m, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-5)


def test_mcmc_analitik_posteriorga_yaqin():
    X, y = data(deg=2)
    s2, t2 = 0.09, 4.0
    m, S = posterior_gauss(X, y, s2, t2)
    r = np.random.default_rng(5)
    s, acc, _ = metropolis_hastings(lambda w: log_posterior(w, X, y, s2, t2), r.normal(size=3), 60000, 0.1, r,
                                    n_warmup=10000, adapt_cov=True)
    assert 0.1 < acc < 0.7
    sd = np.sqrt(np.diag(S))
    assert np.all(np.abs(s.mean(0) - m) / sd < 0.15)
    assert np.all(np.abs(s.std(0) / sd - 1) < 0.1)


def test_mcmc_log_zichlik_garov_gauss_uchun_aniq_va_rhat():
    # standart normal nishon: o'rtacha 0, std 1; 4 zanjir R-hat ~ 1
    ch = []
    for c in range(4):
        r = np.random.default_rng(c)
        s, _, _ = metropolis_hastings(lambda w: -0.5 * w @ w, r.normal(scale=3, size=1), 20000, 1.0, r, n_warmup=2000)
        ch.append(s[:, 0])
    ch = np.array(ch)
    assert abs(ch.mean()) < 0.05 and abs(ch.std() - 1) < 0.05
    assert gelman_rubin(ch) < 1.02
    assert autocorr_ess(ch[0]) > 500


def test_qamrov_taxminan_95_foiz():
    X, y = data(n=40, deg=3)
    Xt, yt = data(seed=9, n=2000, deg=3)
    m, S = posterior_gauss(X, y, 0.09, 4.0)
    mean, var = predictive(Xt, m, S, 0.09)
    cover = np.mean(np.abs(yt - mean) < 1.96 * np.sqrt(var))
    assert 0.90 < cover < 0.99   # model sin uchun biroz noto'g'ri bo'lsa ham deyarli 95%
