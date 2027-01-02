import sys
from pathlib import Path
import numpy as np
from sklearn.datasets import load_wine, make_moons
from sklearn.neighbors import KNeighborsClassifier, KDTree as SKKD
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from knn import KDTree, KNNClassifier, pairwise_dist  # noqa: E402


def wine():
    X, y = load_wine(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte


def test_shakllar_va_masofa():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(7, 4)), rng.normal(size=(5, 4))
    for m in ("euclidean", "manhattan", "cosine"):
        assert pairwise_dist(A, B, m).shape == (7, 5)
    from scipy.spatial.distance import cdist
    for m, s in (("euclidean", "euclidean"), ("manhattan", "cityblock"), ("cosine", "cosine")):
        assert np.allclose(pairwise_dist(A, B, m), cdist(A, B, s), atol=1e-9)


def test_sklearn_bilan_mos():
    Xtr, Xte, ytr, yte = wine()
    for w in ("uniform", "distance"):
        for k in (1, 5, 15):
            a = KNNClassifier(k, weights=w).fit(Xtr, ytr)
            b = KNeighborsClassifier(k, weights=w).fit(Xtr, ytr)
            assert (a.predict(Xte) == b.predict(Xte)).all()
            assert np.abs(a.predict_proba(Xte) - b.predict_proba(Xte)).max() < 1e-9


def test_aniqlik_yuqori():
    Xtr, Xte, ytr, yte = wine()
    assert KNNClassifier(5).fit(Xtr, ytr).score(Xte, yte) > 0.93


def test_k1_trenirovka_mukammal():
    X, y = make_moons(200, noise=0.3, random_state=0)
    assert KNNClassifier(1).fit(X, y).score(X, y) == 1.0


def test_kdtree_brute_bilan_bir_xil():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(800, 3)); Q = rng.normal(size=(40, 3))
    t = KDTree(X, leaf_size=10)
    ref = SKKD(X)
    for q in Q:
        d, i = t.query(q, 7)
        dr, ir = ref.query(q[None], 7)
        assert np.allclose(d, dr[0], atol=1e-9) and (np.sort(i) == np.sort(ir[0])).all()


def test_kdtree_past_o_lchovda_tejaydi():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(4000, 2)); t = KDTree(X)
    for q in rng.normal(size=(30, 2)):
        t.query(q, 5)
    assert t.n_dist / 30 < 0.2 * len(X)
