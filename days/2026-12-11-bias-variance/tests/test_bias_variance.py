import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sklearn.linear_model import Ridge
from bias_variance import (tajriba, vandermonde, ridge_fit, bashorat, namuna_ol, SIGMA)


def test_shakllar():
    X = vandermonde(np.linspace(0, 1, 10), 4)
    assert X.shape == (10, 5)
    r = tajriba(3, R=20, n_train=20)
    assert r["P"].shape == (20, 200)


def test_dekompozitsiya_yigindisi_test_mse_ga_yaqin():
    for d in (1, 4, 12):
        r = tajriba(d, R=400, seed=7)
        assert abs(r["yigindi"] - r["test_mse"]) < 0.01 + 0.05 * r["test_mse"]


def test_sodda_model_bias_katta_murakkab_model_variance_katta():
    a, b = tajriba(1, R=200), tajriba(12, R=200)
    assert a["bias2"] > 10 * b["bias2"]
    assert b["variance"] > 10 * a["variance"]


def test_optimal_daraja_oraliqda_test_mse_eng_kichik():
    mse = {d: tajriba(d, R=200, seed=1)["test_mse"] for d in (1, 4, 12)}
    assert mse[4] < mse[1] and mse[4] < mse[12]


def test_ridge_variance_kamaytiradi():
    v0 = tajriba(12, lam=1e-8, R=200)["variance"]
    v1 = tajriba(12, lam=1e-1, R=200)["variance"]
    assert v1 < v0 / 5


def test_sklearn_bilan_mos():
    rng = np.random.default_rng(0)
    x, y = namuna_ol(30, rng)
    xt = np.linspace(0, 1, 50)
    mine = bashorat(ridge_fit(vandermonde(x, 5), y, 0.05), xt, 5)
    m = Ridge(alpha=0.05).fit(vandermonde(x, 5)[:, 1:], y)
    assert np.abs(mine - m.predict(vandermonde(xt, 5)[:, 1:])).max() < 1e-6
