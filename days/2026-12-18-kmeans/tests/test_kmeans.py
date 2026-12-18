import sys
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans as SK
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from kmeans import KMeans, init_kmeanspp, silhouette, sqdist  # noqa: E402

X, y = make_blobs(300, centers=3, random_state=1)


def test_sqdist_toogri():
    C = X[:3]
    ref = ((X[:, None, :] - C[None]) ** 2).sum(-1)
    assert np.allclose(sqdist(X, C), ref)


def test_shakllar_va_markazlar_ortacha():
    m = KMeans(3).fit(X)
    assert m.centers_.shape == (3, 2) and m.labels_.shape == (300,)
    for j in range(3):
        assert np.allclose(m.centers_[j], X[m.labels_ == j].mean(0), atol=1e-4)


def test_inertia_monoton_kamayadi():
    h = KMeans(3, n_init=1, seed=2).fit(X).history_
    assert all(h[i + 1] <= h[i] + 1e-9 for i in range(len(h) - 1))


def test_sklearn_bilan_moslik():
    mine = KMeans(3, seed=0).fit(X)
    sk = SK(n_clusters=3, n_init=10, random_state=0).fit(X)
    assert abs(mine.inertia_ - sk.inertia_) / sk.inertia_ < 1e-3
    assert adjusted_rand_score(mine.labels_, sk.labels_) > 0.99


def test_silhouette_sklearn_bilan():
    lab = KMeans(3).fit(X).labels_
    assert abs(silhouette(X, lab) - silhouette_score(X, lab)) < 1e-9


def test_kmeanspp_markazlar_turlicha_va_takrorlanuvchan():
    C1 = init_kmeanspp(X, 3, np.random.default_rng(0))
    C2 = init_kmeanspp(X, 3, np.random.default_rng(0))
    assert np.array_equal(C1, C2) and len(np.unique(C1, axis=0)) == 3


def test_predict_va_aniqlik():
    m = KMeans(3).fit(X)
    assert (m.predict(X) == m.labels_).all()
    assert adjusted_rand_score(y, m.labels_) > 0.9
