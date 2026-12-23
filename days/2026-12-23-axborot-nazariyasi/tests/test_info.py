import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp as sp_lse
from scipy.special import log_softmax as sp_ls
from scipy.stats import entropy as sp_entropy
from sklearn.datasets import load_iris
from sklearn.metrics import log_loss, mutual_info_score
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from info import *  # noqa


def rp(r, k):
    p = r.random(k) + 0.05
    return p / p.sum()


def test_entropiya_kl_scipy_bilan_mos():
    r = np.random.default_rng(0)
    for _ in range(20):
        p, q = rp(r, 6), rp(r, 6)
        assert abs(entropiya(p) - sp_entropy(p)) < 1e-12
        assert abs(kl(p, q) - sp_entropy(p, q)) < 1e-12
        assert abs(entropiya(p, 2) - sp_entropy(p, base=2)) < 1e-12
        # asosiy aynan: H(p,q) = H(p) + KL(p||q)
        assert abs(kross_entropiya(p, q) - entropiya(p) - kl(p, q)) < 1e-12
        assert kl(p, q) >= 0 and abs(kl(p, p)) < 1e-15  # Gibbs tengsizligi
        assert abs(js(p, q) - js(q, p)) < 1e-15 and js(p, q) <= np.log(2) + 1e-12


def test_kl_nosimmetrik_va_cheksiz():
    p, q = np.array([0.9, 0.1]), np.array([0.5, 0.5])
    assert abs(kl(p, q) - kl(q, p)) > 0.05
    assert kl(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == float("inf")
    assert js(np.array([0.5, 0.5]), np.array([1.0, 0.0])) < np.log(2)  # JS chekli
    assert abs(entropiya(np.ones(8) / 8, 2) - 3.0) < 1e-12  # tekis 8 holat = 3 bit


def test_softmax_ce_sklearn_log_loss_va_barqarorlik():
    r = np.random.default_rng(1)
    z = r.normal(scale=3, size=(50, 4))
    y = r.integers(0, 4, 50)
    P = np.exp(sp_ls(z, axis=1))
    assert abs(softmax_ce(z, y) - log_loss(y, P, labels=range(4))) < 1e-10
    assert np.allclose(logsumexp(z), sp_lse(z, axis=-1))
    big = z * 400  # katta logitlar
    assert np.isnan(naive_softmax_ce(big, y)) or np.isinf(naive_softmax_ce(big, y))
    assert np.isfinite(softmax_ce(big, y))


def test_ozaro_axborot_sklearn_va_xossalar():
    r = np.random.default_rng(2)
    x = r.integers(0, 3, 500)
    y = (x + r.integers(0, 2, 500)) % 3  # x ga bog'liq
    z = r.integers(0, 3, 500)             # mustaqil
    assert abs(ozaro_axborot(x, y) - mutual_info_score(x, y)) < 1e-12
    assert ozaro_axborot(x, y) > 10 * ozaro_axborot(x, z)
    assert abs(ozaro_axborot(x, x) - sinf_entropiyasi(x)) < 1e-12  # I(X;X)=H(X)


def test_axborot_yutugi_sklearn_daraxt_ildizi_bilan_bir_xil():
    X, y = load_iris(return_X_y=True)
    j, t, ig = eng_yaxshi_bolinish(X, y)
    tr = DecisionTreeClassifier(criterion="entropy", max_depth=1, random_state=0).fit(X, y).tree_
    # petal length (2) va petal width (3) setosa'ni bir xil mukammal ajratadi (teng IG),
    # sklearn tasodifiy tartib bilan birini tanlaydi -> belgini emas, IG qiymatini solishtiramiz
    n = tr.weighted_n_node_samples
    ig_sk = tr.impurity[0] - (n[1] * tr.impurity[1] + n[2] * tr.impurity[2]) / n[0]
    assert abs(ig / np.log(2) - ig_sk) < 1e-9  # sklearn entropiyani bitlarda (log2) hisoblaydi
    assert j in (2, 3)
    # iris: birinchi bo'linish setosa'ni ajratadi: IG = H(y) - (2/3) ln 2
    assert abs(ig - (np.log(3) - 2 / 3 * np.log(2))) < 1e-9
