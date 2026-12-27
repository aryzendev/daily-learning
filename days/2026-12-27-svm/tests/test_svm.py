import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import make_blobs, make_moons
from sklearn.svm import SVC as SkSVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from svm import SVC, fit_primal_linear, primal_objective, rbf_kernel  # noqa: E402


def test_qolda_hisob_ikki_nuqta():
    # x=-1 (y=-1), x=+1 (y=+1): maksimal marjin w=1, b=0, ikkala nuqta tayanch vektor, alpha=0.5
    X = np.array([[-1.], [1.]]); y = np.array([0, 1])
    m = SVC(C=10, kernel="linear", tol=1e-10).fit(X, y)
    assert np.allclose(m.coef_, [1.0], atol=1e-6) and abs(m.b_) < 1e-6
    assert np.allclose(m.alpha_, [0.5, 0.5], atol=1e-6)


def test_dual_cheklovlar():
    X, y = make_moons(120, noise=.3, random_state=0)
    C = 2.0
    m = SVC(C=C, kernel="rbf", gamma=1.0).fit(X, y)
    assert (m.alpha_ >= -1e-12).all() and (m.alpha_ <= C + 1e-12).all()
    assert abs((m.alpha_ * m.y_signed_).sum()) < 1e-8      # sum alpha_i y_i = 0


def test_rbf_yadro_xossalari():
    A = np.random.default_rng(0).normal(size=(6, 3))
    K = rbf_kernel(A, A, 0.5)
    assert K.shape == (6, 6) and np.allclose(K, K.T) and np.allclose(np.diag(K), 1)
    assert np.linalg.eigvalsh(K).min() > -1e-10             # musbat yarim-aniq


def test_sklearn_bilan_moslik_rbf():
    X, y = make_moons(200, noise=.25, random_state=3)
    mine = SVC(C=1.0, kernel="rbf", gamma=1.0).fit(X, y)
    sk = SkSVC(C=1.0, kernel="rbf", gamma=1.0, tol=1e-4).fit(X, y)
    assert np.abs(mine.decision_function(X) - sk.decision_function(X)).max() < 1e-3
    assert (mine.predict(X) == sk.predict(X)).all()
    assert set(mine.support_) == set(sk.support_)


def test_chiziqli_w_sklearn_bilan_mos():
    X, y = make_blobs(150, centers=[[-1, -1], [1, 1]], cluster_std=1.1, random_state=0)
    mine = SVC(C=1.0, kernel="linear").fit(X, y)
    sk = SkSVC(C=1.0, kernel="linear", tol=1e-4).fit(X, y)
    assert np.allclose(mine.coef_, sk.coef_.ravel(), atol=1e-3)
    assert abs(mine.b_ - sk.intercept_[0]) < 1e-3


def test_primal_dual_bir_optimum():
    X, y = make_blobs(150, centers=[[-1, -1], [1, 1]], cluster_std=1.1, random_state=0)
    ys = np.where(y == 1, 1., -1.)
    m = SVC(C=1.0, kernel="linear").fit(X, y)
    p_dual = primal_objective(m.coef_, m.b_, X, ys, 1.0)
    w, b, hist, _ = fit_primal_linear(X, y, C=1.0, epochs=3000)
    assert abs(m.dual_obj_ + p_dual) < 1e-2                  # kuchli dualilik: primal = -dual
    assert hist.min() <= p_dual * 1.005 and hist.min() >= p_dual - 1e-3
    assert hist[-1] < hist[0]                              # maqsad kamayadi


def test_aniqlik_va_shakllar():
    X, y = make_moons(300, noise=.2, random_state=0)
    m = SVC(C=1.0, kernel="rbf", gamma=1.0).fit(X[:200], y[:200])
    assert m.decision_function(X[200:]).shape == (100,)
    assert m.score(X[200:], y[200:]) > 0.9
