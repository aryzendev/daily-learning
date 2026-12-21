"""Gradient boosting NumPy'da noldan: regressiya (MSE) va ikkilik klassifikatsiya (log-loss)."""
import numpy as np


class RegTree:
    """Kichik regressiya daraxti. Bo'linish mezoni — MSE kamayishi.
    Barg qiymati = sum(g) / sum(h). MSE uchun h=1 (oddiy o'rtacha),
    log-loss uchun h=p(1-p) (Nyuton qadami)."""

    def __init__(self, max_depth=3, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, g, h=None):
        h = np.ones(len(g)) if h is None else h
        self.root = self._build(X, g, h, 0)
        return self

    def _split(self, X, g):
        n = len(g)
        best = (0.0, None, None)  # (yutuq, belgi, chegara)
        total = g.sum()
        for j in range(X.shape[1]):
            order = np.argsort(X[:, j], kind="stable")
            xs, gs = X[order, j], g[order]
            cl = np.cumsum(gs)[:-1]              # chap guruh yig'indisi
            nl = np.arange(1, n)                 # chap guruh o'lchami
            nr = n - nl
            # SSE kamayishi = SL^2/nL + SR^2/nR - S^2/n
            gain = cl ** 2 / nl + (total - cl) ** 2 / nr - total ** 2 / n
            ok = (xs[1:] > xs[:-1]) & (nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
            if not ok.any():
                continue
            gain = np.where(ok, gain, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best[0] + 1e-12:
                best = (gain[i], j, (xs[i] + xs[i + 1]) / 2)
        return best

    def _build(self, X, g, h, depth):
        leaf = {"value": g.sum() / max(h.sum(), 1e-12)}
        if depth >= self.max_depth or len(g) < 2 * self.min_samples_leaf:
            return leaf
        gain, j, thr = self._split(X, g)
        if j is None:
            return leaf
        m = X[:, j] <= thr
        return {"j": j, "thr": thr,
                "left": self._build(X[m], g[m], h[m], depth + 1),
                "right": self._build(X[~m], g[~m], h[~m], depth + 1)}

    def predict(self, X):
        out = np.empty(len(X))
        for i, x in enumerate(X):
            node = self.root
            while "value" not in node:
                node = node["left"] if x[node["j"]] <= node["thr"] else node["right"]
            out[i] = node["value"]
        return out


class GBRegressor:
    """F_0 = mean(y);  F_m = F_{m-1} + lr * tree_m(qoldiq),  qoldiq = y - F_{m-1} (MSE manfiy gradienti)."""

    def __init__(self, n_estimators=100, lr=0.1, max_depth=3):
        self.n_estimators, self.lr, self.max_depth = n_estimators, lr, max_depth

    def fit(self, X, y):
        self.f0 = y.mean()
        self.trees = []
        F = np.full(len(y), self.f0)
        self.train_loss = [np.mean((y - F) ** 2)]
        for _ in range(self.n_estimators):
            t = RegTree(self.max_depth).fit(X, y - F)
            F = F + self.lr * t.predict(X)
            self.trees.append(t)
            self.train_loss.append(np.mean((y - F) ** 2))
        return self

    def staged_predict(self, X):
        """Har bir bosqichdan keyingi bashorat (ro'yxat)."""
        F = np.full(len(X), self.f0)
        out = []
        for t in self.trees:
            F = F + self.lr * t.predict(X)
            out.append(F.copy())
        return out

    def predict(self, X):
        return self.staged_predict(X)[-1] if self.trees else np.full(len(X), self.f0)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class GBClassifier:
    """Ikkilik klassifikatsiya. F — log-odds. F_0 = log(p/(1-p)).
    Manfiy gradient: r = y - p.  Barg: sum(r)/sum(p(1-p)) (Nyuton qadami)."""

    def __init__(self, n_estimators=100, lr=0.1, max_depth=3):
        self.n_estimators, self.lr, self.max_depth = n_estimators, lr, max_depth

    @staticmethod
    def _logloss(y, p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def fit(self, X, y):
        p0 = y.mean()
        self.f0 = np.log(p0 / (1 - p0))
        self.trees = []
        F = np.full(len(y), self.f0)
        self.train_loss = [self._logloss(y, sigmoid(F))]
        for _ in range(self.n_estimators):
            p = sigmoid(F)
            t = RegTree(self.max_depth).fit(X, y - p, p * (1 - p))
            F = F + self.lr * t.predict(X)
            self.trees.append(t)
            self.train_loss.append(self._logloss(y, sigmoid(F)))
        return self

    def decision_function(self, X):
        F = np.full(len(X), self.f0)
        for t in self.trees:
            F = F + self.lr * t.predict(X)
        return F

    def predict_proba(self, X):
        p = sigmoid(self.decision_function(X))
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)
