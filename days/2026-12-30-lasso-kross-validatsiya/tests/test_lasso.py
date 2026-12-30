import sys, warnings
from pathlib import Path
import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from lasso import (ElasticNetCD, alpha_max, cv_path, kfold_indices, lasso_path,  # noqa: E402
                   make_alphas, select_alpha, soft_threshold)

warnings.filterwarnings("ignore")


def data(n=120, p=15, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    w = np.zeros(p); w[:3] = [3, -2, 1.5]
    return X, X @ w + 0.5 + rng.normal(size=n), w


def test_soft_threshold():
    assert np.allclose(soft_threshold(np.array([-3., -0.5, 0., 0.5, 3.]), 1.0), [-2, 0, 0, 0, 2])


def test_lasso_sklearn_bilan_mos():
    X, y, _ = data()
    for a in (0.05, 0.3, 1.0):
        m = ElasticNetCD(a).fit(X, y)
        s = Lasso(alpha=a, tol=1e-12, max_iter=100000).fit(X, y)
        assert np.abs(m.coef_ - s.coef_).max() < 1e-6
        assert abs(m.intercept_ - s.intercept_) < 1e-6


def test_elastic_net_va_ridge_limiti():
    X, y, _ = data()
    m = ElasticNetCD(0.2, 0.4).fit(X, y)
    s = ElasticNet(alpha=0.2, l1_ratio=0.4, tol=1e-12, max_iter=100000).fit(X, y)
    assert np.abs(m.coef_ - s.coef_).max() < 1e-6
    # l1_ratio=0: Ridge. sklearn Ridge maqsadi ||.||^2 + a||w||^2 => alpha_ridge = n * alpha / 1 * 0.5*2
    r = ElasticNetCD(0.2, 0.0).fit(X, y)
    rr = Ridge(alpha=0.2 * len(y)).fit(X, y)
    assert np.abs(r.coef_ - rr.coef_).max() < 1e-6


def test_kkt_shartlari():
    X, y, _ = data(); a = 0.25
    m = ElasticNetCD(a).fit(X, y)
    g = (X - X.mean(0)).T @ (y - m.predict(X)) / len(y)   # -gradient (silliq qism)
    nz = m.coef_ != 0
    assert np.allclose(g[nz], a * np.sign(m.coef_[nz]), atol=1e-6)
    assert np.all(np.abs(g[~nz]) <= a + 1e-6)


def test_alpha_max_hammasi_nol_va_yol_siyrakligi():
    X, y, _ = data()
    am = alpha_max(X, y)
    assert np.all(ElasticNetCD(am * 1.0001).fit(X, y).coef_ == 0)
    assert np.any(ElasticNetCD(am * 0.9).fit(X, y).coef_ != 0)
    al = make_alphas(X, y, n_alphas=30) * 1.0001   # alpha_max aynan chegarada: yaxlitlash xatosi
    c, _ = lasso_path(X, y, al)
    nz = (c != 0).sum(1)
    assert nz[0] == 0 and nz[-1] > nz[0] and nz[-1] >= 3
    assert np.all(np.diff(nz) >= -2)   # taxminan monoton o'sadi


def test_kfold_bolinish():
    folds = kfold_indices(103, 5, seed=2)
    allv = np.concatenate(folds)
    assert len(folds) == 5 and sorted(allv) == list(range(103))   # kesishmaydi va to'liq
    assert max(map(len, folds)) - min(map(len, folds)) <= 1


def test_cv_haqiqiy_belgilarni_topadi():
    X, y, w = data(n=200)
    al = make_alphas(X, y, n_alphas=40)
    errs = cv_path(X, y, al, k=5, seed=0)
    assert errs.shape == (5, 40)
    imin, i1 = select_alpha(al, errs)
    assert al[i1] >= al[imin]                      # 1-SE oddiyroq (alpha kattaroq) model
    c, _ = lasso_path((X - X.mean(0)) / X.std(0), y, al)
    assert set(np.where(w != 0)[0]) <= set(np.where(c[imin] != 0)[0])
    # CV xatosi shovqin dispersiyasi (1.0) ga yaqin
    assert errs.mean(0)[imin] < 1.5
