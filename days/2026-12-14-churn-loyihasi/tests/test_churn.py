import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import clean, make_churn_data
from pipeline import Winsorizer, best_threshold, make_models, make_pipeline


def _split():
    df = clean(make_churn_data(seed=1))
    X, y = df.drop(columns="churn"), df.churn
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=1)


def test_clean_removes_duplicates_and_data_is_dirty():
    raw = make_churn_data(seed=1)
    df = clean(raw)
    assert len(df) < len(raw)
    assert df.isna().sum().sum() > 0          # NaN ataylab bor
    assert 0.2 < df.churn.mean() < 0.8


def test_pipeline_handles_nan_and_shapes():
    Xtr, Xte, ytr, yte = _split()
    pipe = make_pipeline(make_models()["LogReg"]).fit(Xtr, ytr)
    p = pipe.predict_proba(Xte)
    assert p.shape == (len(Xte), 2) and not np.isnan(p).any()
    Xnew = Xte.copy(); Xnew.iloc[0, 1] = "noma'lum"      # ko'rinmagan kategoriya qulamasligi kerak
    assert pipe.predict_proba(Xnew).shape[0] == len(Xte)


def test_models_beat_baseline_auc():
    Xtr, Xte, ytr, yte = _split()
    for name, m in make_models().items():
        auc = roc_auc_score(yte, make_pipeline(m).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
        assert auc > 0.70, (name, auc)


def test_winsorizer_uses_train_statistics_only():
    tr = np.arange(100.0).reshape(-1, 1)
    w = Winsorizer().fit(tr)
    out = w.transform(np.array([[1000.0], [-1000.0]]))
    assert out[0, 0] <= 99 and out[1, 0] >= 0


def test_best_threshold_in_range_and_beats_default_on_skewed():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.2).astype(int)
    proba = np.clip(0.15 + 0.2 * y + rng.normal(0, 0.1, 1000), 0, 1)
    t = best_threshold(y, proba)
    from sklearn.metrics import f1_score
    assert 0.05 <= t <= 0.95 and f1_score(y, proba >= t) >= f1_score(y, proba >= 0.5)
