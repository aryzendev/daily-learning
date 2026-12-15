import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tree import DecisionTree, RandomForest, best_split, gini  # noqa: E402


def test_gini_qiymatlari():
    assert gini(np.array([0, 0, 0]), 2) == 0.0
    assert gini(np.array([0, 1, 0, 1]), 2) == pytest.approx(0.5)
    assert gini(np.array([0, 1, 2]), 3) == pytest.approx(1 - 3 * (1 / 3) ** 2)


def test_best_split_mukammal_ajratadi():
    X = np.array([[1.], [2.], [3.], [10.], [11.], [12.]])
    y = np.array([0, 0, 0, 1, 1, 1])
    gain, j, thr = best_split(X, y, 2, [0])
    assert j == 0 and thr == pytest.approx(6.5) and gain == pytest.approx(0.5)


def test_shakllar_va_ehtimollar():
    X, y = make_moons(100, noise=0.2, random_state=0)
    for m in (DecisionTree(max_depth=3), RandomForest(n_trees=5)):
        m.fit(X, y)
        p = m.predict_proba(X)
        assert p.shape == (100, 2) and m.predict(X).shape == (100,)
        assert np.allclose(p.sum(1), 1)


def test_cheksiz_daraxt_train_ni_yodlaydi():
    X, y = make_moons(200, noise=0.3, random_state=1)
    assert np.mean(DecisionTree().fit(X, y).predict(X) == y) == 1.0


def test_max_depth_hurmat_qilinadi():
    X, y = make_moons(200, noise=0.3, random_state=1)
    assert DecisionTree(max_depth=3).fit(X, y).depth() <= 3


def test_sklearn_bilan_yaqin():
    d = load_breast_cancer()
    Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=.3, random_state=42, stratify=d.target)
    mine = DecisionTree(max_depth=4).fit(Xtr, ytr)
    sk = DecisionTreeClassifier(max_depth=4, random_state=42).fit(Xtr, ytr)
    assert np.mean(mine.predict(Xte) == sk.predict(Xte)) > 0.95
    assert abs(np.mean(mine.predict(Xte) == yte) - sk.score(Xte, yte)) < 0.04


def test_forest_aniqligi_va_oob():
    d = load_breast_cancer()
    Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=.3, random_state=42, stratify=d.target)
    rf = RandomForest(n_trees=40, random_state=0).fit(Xtr, ytr)
    assert np.mean(rf.predict(Xte) == yte) > 0.92
    assert abs(rf.oob_score_ - np.mean(rf.predict(Xte) == yte)) < 0.08
    assert rf.importances_.sum() == pytest.approx(1.0)


def test_takrorlanuvchanlik():
    X, y = make_moons(100, noise=0.3, random_state=0)
    a = RandomForest(n_trees=5, random_state=3).fit(X, y).predict_proba(X)
    b = RandomForest(n_trees=5, random_state=3).fit(X, y).predict_proba(X)
    assert np.array_equal(a, b)
