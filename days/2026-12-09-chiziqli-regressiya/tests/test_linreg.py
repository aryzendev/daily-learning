import os, sys
import numpy as np
from sklearn.datasets import load_diabetes, make_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from linreg import ChiziqliRegressiya, Standartlash, r2


def test_shakllar():
    X, y = make_regression(n_samples=50, n_features=4, random_state=0)
    m = ChiziqliRegressiya().fit(X, y)
    assert m.w.shape == (5,)
    assert m.predict(X).shape == (50,)


def test_normal_sklearn_bilan_mos():
    X, y = make_regression(n_samples=100, n_features=5, noise=5, random_state=1)
    m = ChiziqliRegressiya("normal").fit(X, y)
    sk = LinearRegression().fit(X, y)
    assert np.allclose(m.w[1:], sk.coef_, atol=1e-6)
    assert np.isclose(m.w[0], sk.intercept_, atol=1e-6)


def test_gd_loss_kamayadi_va_normalga_yaqin():
    X, y = make_regression(n_samples=100, n_features=3, noise=1, random_state=2)
    X = Standartlash().fit(X).transform(X)
    gd = ChiziqliRegressiya("gd", lr=0.1, epochs=2000).fit(X, y)
    assert gd.loss_tarixi[-1] < gd.loss_tarixi[0] * 1e-3
    nrm = ChiziqliRegressiya("normal").fit(X, y)
    assert np.allclose(gd.w, nrm.w, atol=1e-3)


def test_ridge_sklearn_bilan_mos():
    X, y = make_regression(n_samples=80, n_features=4, noise=3, random_state=3)
    a = 2.0
    m = ChiziqliRegressiya("normal", alpha=a).fit(X, y)
    sk = Ridge(alpha=a * len(y)).fit(X, y)
    assert np.allclose(m.w[1:], sk.coef_, atol=1e-6)


def test_diabetes_r2_chegarasi():
    X, y = load_diabetes(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
    sc = Standartlash().fit(Xtr)
    m = ChiziqliRegressiya().fit(sc.transform(Xtr), ytr)
    assert r2(yte, m.predict(sc.transform(Xte))) > 0.4
