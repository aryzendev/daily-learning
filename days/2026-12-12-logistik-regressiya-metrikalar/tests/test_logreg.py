import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from logreg import *


def malumot():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1, stratify=y)
    Xtr, Xte = standartlash(Xtr, Xte)
    return Xtr, Xte, ytr, yte


def test_sigmoid_barqaror_va_shakl():
    z = np.array([-1000.0, 0.0, 1000.0])
    s = sigmoid(z)
    assert s.shape == z.shape and np.all(np.isfinite(s))
    assert np.allclose(s, [0, 0.5, 1])


def test_gradient_sonli_gradient_bilan_mos():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(30, 4)), rng.integers(0, 2, 30).astype(float)
    w, b, lam = rng.normal(size=4), 0.3, 0.1
    gw, gb = gradient(w, b, X, y, lam)
    h = 1e-6
    for j in range(4):
        e = np.zeros(4); e[j] = h
        num = (loss(w + e, b, X, y, lam) - loss(w - e, b, X, y, lam)) / (2 * h)
        assert abs(num - gw[j]) < 1e-6
    numb = (loss(w, b + h, X, y, lam) - loss(w, b - h, X, y, lam)) / (2 * h)
    assert abs(numb - gb) < 1e-6


def test_yoqotish_kamayadi_va_aniqlik_yuqori():
    Xtr, Xte, ytr, yte = malumot()
    m = LogisticRegressionGD(lr=0.5, n_iter=500, lam=0.01).fit(Xtr, ytr)
    assert m.tarix[-1] < m.tarix[0] * 0.5
    assert np.all(np.diff(m.tarix) <= 1e-12)          # monoton kamayadi
    assert (m.predict(Xte) == yte).mean() > 0.94


def test_sklearn_bilan_moslik_vaznlar_va_ehtimol():
    Xtr, Xte, ytr, yte = malumot()
    lam = 0.01
    sk = LogisticRegression(C=1 / (lam * len(ytr)), tol=1e-10, max_iter=5000).fit(Xtr, ytr)
    nt = LogisticRegressionNewton(n_iter=20, lam=lam).fit(Xtr, ytr)
    assert np.allclose(nt.w, sk.coef_[0], atol=1e-4)
    assert abs(nt.b - sk.intercept_[0]) < 1e-4
    assert np.max(np.abs(nt.predict_proba(Xte) - sk.predict_proba(Xte)[:, 1])) < 1e-4


def test_nyuton_gd_dan_tezroq():
    Xtr, _, ytr, _ = malumot()
    nt = LogisticRegressionNewton(n_iter=8, lam=0.01).fit(Xtr, ytr)
    gd = LogisticRegressionGD(lr=0.5, n_iter=8, lam=0.01).fit(Xtr, ytr)
    assert nt.tarix[-1] < gd.tarix[-1]


def test_metrikalar_sklearn_bilan_mos():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 200)
    s = np.clip(0.3 * y + rng.normal(0.4, 0.25, 200), 0, 1)
    s = np.round(s, 1)                                # teng ballar bo'lsin
    yh = (s >= 0.5).astype(int)
    assert np.array_equal(confusion(y, yh), confusion_matrix(y, yh))
    a, p, r, f = prf(y, yh)
    assert abs(p - precision_score(y, yh)) < 1e-12
    assert abs(r - recall_score(y, yh)) < 1e-12
    assert abs(f - f1_score(y, yh)) < 1e-12
    assert abs(roc_auc(y, s) - roc_auc_score(y, s)) < 1e-12
    fpr, tpr = roc_curve(y, s)
    assert abs(auc_trapezoid(fpr, tpr) - roc_auc_score(y, s)) < 1e-12
    assert fpr[0] == 0 and tpr[0] == 0 and fpr[-1] == 1 and tpr[-1] == 1


def test_standartlash_leakage_yoq():
    Xtr = np.array([[0.0], [2.0]]); Xte = np.array([[10.0]])
    a, b = standartlash(Xtr, Xte)
    assert np.allclose(a.mean(0), 0) and np.allclose(b, 9.0)   # test train statistikasi bilan
