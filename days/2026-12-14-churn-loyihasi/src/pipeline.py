"""Preprocessing + model pipeline'lari va baholash yordamchilari."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["tenure", "monthly_charges", "support_calls"]
CAT = ["contract", "internet"]


class Winsorizer:
    """Outlierlarni train'dan o'rganilgan 1% / 99% kvantillarga qirqadi (fit faqat train'da!)."""

    def fit(self, X, y=None):
        self.lo_ = np.nanpercentile(X, 1, axis=0)
        self.hi_ = np.nanpercentile(X, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **p):
        return self

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def get_feature_names_out(self, names=None):
        return np.asarray(names)


def make_preprocessor(winsor=True):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if winsor:
        steps.append(("win", Winsorizer()))
    steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(steps), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])


def make_models(seed=0):
    return {
        "LogReg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                               class_weight="balanced", random_state=seed, n_jobs=1),
        "GradBoost": GradientBoostingClassifier(n_estimators=150, max_depth=2, random_state=seed),
    }


def make_pipeline(model, winsor=True):
    return Pipeline([("prep", make_preprocessor(winsor)), ("model", model)])


def best_threshold(y, proba):
    """F1'ni maksimallashtiradigan chegarani topadi (validatsiya to'plamida!)."""
    from sklearn.metrics import f1_score
    ts = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, proba >= t) for t in ts]
    return float(ts[int(np.argmax(f1s))])
