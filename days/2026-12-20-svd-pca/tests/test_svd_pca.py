import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA as SkPCA

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from svd_pca import PCA, low_rank, pinv_solve, power_iteration_svd, svd_eigh

X = load_digits(return_X_y=True)[0].astype(float)


def test_svd_shapes_and_reconstruction():
    U, S, Vt = svd_eigh(X)
    assert U.shape[0] == 1797 and Vt.shape[1] == 64 and U.shape[1] == len(S) == Vt.shape[0]
    assert np.allclose((U * S) @ Vt, X, atol=1e-6)
    assert np.allclose(U.T @ U, np.eye(len(S)), atol=1e-6)      # U ortonormal
    assert np.all(np.diff(S) <= 1e-9)                          # kamayish tartibi


def test_singular_values_match_numpy():
    _, S, _ = svd_eigh(X)
    S_np = np.linalg.svd(X, compute_uv=False)[: len(S)]
    assert np.allclose(S, S_np, rtol=1e-6)


def test_power_iteration_matches_numpy():
    _, S, _ = power_iteration_svd(X, 3)
    assert np.allclose(S, np.linalg.svd(X, compute_uv=False)[:3], rtol=1e-4)


def test_eckart_young_error():
    U, S, Vt = svd_eigh(X)
    for k in (3, 10, 25):
        err = np.linalg.norm(X - low_rank(U, S, Vt, k))
        assert np.isclose(err, np.sqrt((S[k:] ** 2).sum()), rtol=1e-6)


def test_pca_matches_sklearn():
    ours = PCA(5).fit(X)
    sk = SkPCA(5, svd_solver="full").fit(X)
    assert np.allclose(ours.explained_variance_, sk.explained_variance_, rtol=1e-8)
    assert np.allclose(ours.explained_variance_ratio_, sk.explained_variance_ratio_, rtol=1e-8)
    assert np.allclose(np.abs(ours.components_), np.abs(sk.components_), atol=1e-8)
    assert np.allclose(np.abs(ours.transform(X)), np.abs(sk.transform(X)), atol=1e-6)


def test_pca_full_rank_roundtrip_and_decorrelation():
    p = PCA(64).fit(X)
    assert np.allclose(p.inverse_transform(p.transform(X)), X, atol=1e-8)
    Z = PCA(5).fit(X).transform(X)
    C = np.cov(Z.T)
    assert np.allclose(C - np.diag(np.diag(C)), 0, atol=1e-6)   # komponentlar korrelyatsiyasiz


def test_pinv_solve_matches_lstsq():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 4)); w = np.array([1., -2, 0.5, 3]); y = A @ w + 0.01 * rng.normal(size=50)
    assert np.allclose(pinv_solve(A, y), np.linalg.lstsq(A, y, rcond=None)[0], atol=1e-8)
