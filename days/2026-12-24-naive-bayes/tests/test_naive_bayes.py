import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB as SkB, GaussianNB as SkG, MultinomialNB as SkM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from naive_bayes import BernoulliNB, GaussianNB, MultinomialNB, logsumexp  # noqa: E402

warnings.filterwarnings("ignore")


def split(loader):
    X, y = loader(return_X_y=True)
    return train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)


def test_logsumexp_barqaror():
    a = np.array([[-1000., -1000.], [0., 0.]])
    assert np.allclose(logsumexp(a), [-1000 + np.log(2), np.log(2)])


def test_gauss_qolda_hisob():
    X = np.array([[1.], [3.], [10.], [12.]]); y = np.array([0, 0, 1, 1])
    m = GaussianNB(var_smoothing=0).fit(X, y)
    assert np.allclose(m.theta_.ravel(), [2, 11]) and np.allclose(m.var_.ravel(), [1, 1])
    assert np.allclose(m.predict([[2.5], [11.5]]), [0, 1])


def test_shakllar_va_ehtimol_yigindisi():
    Xtr, Xte, ytr, _ = split(load_digits)
    for m in (GaussianNB(), MultinomialNB(), BernoulliNB()):
        P = m.fit(Xtr, ytr).predict_proba(Xte)
        assert P.shape == (len(Xte), 10) and np.allclose(P.sum(1), 1)


def test_gauss_sklearn_bilan_mos():
    Xtr, Xte, ytr, _ = split(load_breast_cancer)
    a, b = GaussianNB().fit(Xtr, ytr), SkG().fit(Xtr, ytr)
    assert np.abs(a.predict_proba(Xte) - b.predict_proba(Xte)).max() < 1e-6
    assert (a.predict(Xte) == b.predict(Xte)).all()


def test_multinomial_bernoulli_sklearn_bilan_mos():
    Xtr, Xte, ytr, yte = split(load_digits)
    a, b = MultinomialNB(1.0).fit(Xtr, ytr), SkM(alpha=1.0).fit(Xtr, ytr)
    assert np.allclose(a.predict_log_proba(Xte), b.predict_log_proba(Xte), atol=1e-8)
    c, d = BernoulliNB(1.0).fit(Xtr, ytr), SkB(alpha=1.0, binarize=0.0).fit(Xtr, ytr)
    assert np.allclose(c.predict_log_proba(Xte), d.predict_log_proba(Xte), atol=1e-8)
    assert a.score(Xte, yte) > 0.85


def test_aniqlik_chegarasi():
    Xtr, Xte, ytr, yte = split(load_breast_cancer)
    assert GaussianNB().fit(Xtr, ytr).score(Xte, yte) > 0.90


def test_laplas_nol_ehtimollikni_oldini_oladi():
    X = np.array([[2, 0], [3, 0], [0, 2], [0, 3]], float); y = np.array([0, 0, 1, 1])
    with np.errstate(divide="ignore"):
        assert np.isinf(MultinomialNB(0.0).fit(X, y).feature_log_prob_).any()
    assert np.isfinite(MultinomialNB(1.0).fit(X, y).feature_log_prob_).all()
