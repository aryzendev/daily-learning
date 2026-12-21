import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_friedman1
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gboost import GBClassifier, GBRegressor, RegTree  # noqa: E402

warnings.filterwarnings("ignore")


def reg_data():
    X, y = make_friedman1(300, noise=1.0, random_state=0)
    return train_test_split(X, y, test_size=0.3, random_state=0)


def test_daraxt_ideal_bolinish():
    X = np.array([[1.], [2.], [3.], [10.], [11.], [12.]])
    g = np.array([0., 0., 0., 5., 5., 5.])
    t = RegTree(max_depth=1).fit(X, g)
    assert t.root["thr"] == pytest.approx(6.5)
    assert np.allclose(t.predict(X), g)


def test_shakllar():
    Xtr, Xte, ytr, _ = reg_data()
    m = GBRegressor(10).fit(Xtr, ytr)
    assert m.predict(Xte).shape == (len(Xte),)
    assert len(m.staged_predict(Xte)) == 10 and len(m.train_loss) == 11
    Xc, yc = load_breast_cancer(return_X_y=True)
    c = GBClassifier(5).fit(Xc, yc)
    p = c.predict_proba(Xc)
    assert p.shape == (len(Xc), 2) and np.allclose(p.sum(1), 1)


def test_regressiya_train_xatosi_monoton_kamayadi():
    Xtr, _, ytr, _ = reg_data()
    loss = GBRegressor(30, lr=0.1, max_depth=3).fit(Xtr, ytr).train_loss
    assert all(b <= a + 1e-12 for a, b in zip(loss, loss[1:]))
    assert loss[-1] < 0.3 * loss[0]


def test_klassifikatsiya_loss_kamayadi_va_aniqlik():
    Xc, yc = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.3, random_state=0, stratify=yc)
    c = GBClassifier(50, 0.1, 3).fit(Xtr, ytr)
    assert c.train_loss[-1] < 0.2 * c.train_loss[0]
    assert np.mean(c.predict(Xte) == yte) > 0.92


def test_sklearn_regressor_bilan_mos():
    Xtr, Xte, ytr, yte = reg_data()
    a = GBRegressor(50, 0.1, 3).fit(Xtr, ytr).predict(Xte)
    b = GradientBoostingRegressor(n_estimators=50, learning_rate=0.1, max_depth=3,
                                  random_state=0).fit(Xtr, ytr).predict(Xte)
    assert np.corrcoef(a, b)[0, 1] > 0.999
    assert np.mean(np.abs(a - b)) < 0.1


def test_sklearn_classifier_bilan_mos():
    Xc, yc = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, _ = train_test_split(Xc, yc, test_size=0.3, random_state=0, stratify=yc)
    a = GBClassifier(50, 0.1, 3).fit(Xtr, ytr)
    b = GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, max_depth=3,
                                   random_state=0).fit(Xtr, ytr)
    assert np.mean(a.predict(Xte) == b.predict(Xte)) > 0.97
    assert np.mean(np.abs(a.predict_proba(Xte)[:, 1] - b.predict_proba(Xte)[:, 1])) < 0.02


def test_takrorlanuvchan():
    Xtr, Xte, ytr, _ = reg_data()
    assert np.array_equal(GBRegressor(5).fit(Xtr, ytr).predict(Xte), GBRegressor(5).fit(Xtr, ytr).predict(Xte))
