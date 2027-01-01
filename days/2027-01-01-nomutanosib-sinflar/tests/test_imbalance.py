import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve as sk_prc, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from imbalance import (average_precision, best_threshold, expected_cost, make_fraud_data,
                       precision_recall_curve, random_oversample, roc_auc, smote)


def test_metrics_match_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.1).astype(int)
    s = np.round(rng.normal(y * 0.8, 1.0), 1)          # ataylab teng skorlar (ties) ko'p
    assert abs(roc_auc(y, s) - roc_auc_score(y, s)) < 1e-12
    assert abs(average_precision(y, s) - average_precision_score(y, s)) < 1e-12
    p, r, t = precision_recall_curve(y, s)
    sp, sr, st = sk_prc(y, s)
    assert len(p) == len(t) and abs(r[-1] - 1.0) < 1e-12 and np.all(np.diff(r) >= 0)
    assert np.allclose(np.sort(t), np.sort(st[st >= t.min()]))


def test_data_is_imbalanced_and_accuracy_paradox():
    X, y = make_fraud_data(30000, 0)
    assert X.shape == (30000, 5) and 0.004 < y.mean() < 0.03
    assert 1 - y.mean() > 0.97          # "hech narsa aniqlamaydigan" model ham >97% aniqlikka ega


def test_oversampling_and_smote_balance_classes():
    X, y = make_fraud_data(20000, 1)
    X = X.values
    for f in (random_oversample, smote):
        Xo, yo = f(X, y, seed=0)
        assert Xo.shape[0] == yo.shape[0] and Xo.shape[1] == X.shape[1]
        assert (yo == 1).sum() == (yo == 0).sum()
        assert np.allclose(Xo[:len(y)], X) and np.all(yo[:len(y)] == y)   # asl qatorlar o'zgarmagan


def test_smote_points_lie_between_positives():
    X, y = make_fraud_data(20000, 2); X = X.values
    Xo, yo = smote(X, y, 5, 0)
    P = X[y == 1]; new = Xo[len(y):]
    assert np.all(new >= P.min(0) - 1e-9) and np.all(new <= P.max(0) + 1e-9)
    assert not np.any(np.all(np.isin(new, P), axis=1))    # nusxa emas, yangi nuqtalar


def test_threshold_from_validation_beats_default_and_class_weight_only_shifts_scores():
    X, y = make_fraud_data(60000, 0); X = X.values
    Xtr, Xt, ytr, yt = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
    Xva, Xte, yva, yte = train_test_split(Xt, yt, test_size=0.5, stratify=yt, random_state=0)
    plain = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    bal = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")).fit(Xtr, ytr)
    sv, st = plain.predict_proba(Xva)[:, 1], plain.predict_proba(Xte)[:, 1]
    thr = best_threshold(yva, sv, 1, 50)
    assert expected_cost(yte, st, thr) < expected_cost(yte, st, 0.5)
    bt = bal.predict_proba(Xte)[:, 1]
    assert abs(roc_auc(yte, st) - roc_auc(yte, bt)) < 0.01      # saralash deyarli bir xil
    assert bt.mean() > 5 * yte.mean() and abs(st.mean() - yte.mean()) < 0.5 * yte.mean()  # kalibratsiya buziladi
