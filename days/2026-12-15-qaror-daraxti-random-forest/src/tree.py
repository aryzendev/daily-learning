"""Qaror daraxti (decision tree) va random forest — NumPy'da noldan.

Klassifikatsiya uchun: Gini aralashmasi (impurity) bo'yicha ochko'z (greedy) bo'linish.
"""
import numpy as np


def gini(y, n_classes):
    """Gini aralashmasi: 1 - sum(p_k^2). Sof tugun uchun 0."""
    if len(y) == 0:
        return 0.0
    p = np.bincount(y, minlength=n_classes) / len(y)
    return 1.0 - np.sum(p ** 2)


def best_split(X, y, n_classes, feature_ids, min_samples_leaf=1):
    """Berilgan belgilar orasidan eng yaxshi (belgi, chegara) ni topadi.

    Har belgi bo'yicha saralab, kumulyativ sinf sonlari yordamida barcha
    chegaralarni O(n) da ko'rib chiqadi. (gain, belgi, chegara) qaytaradi.
    """
    n = len(y)
    parent = gini(y, n_classes)
    best = (0.0, None, None)
    for j in feature_ids:
        order = np.argsort(X[:, j], kind="stable")
        xs, ys = X[order, j], y[order]
        onehot = np.eye(n_classes)[ys]
        left_cnt = np.cumsum(onehot, axis=0)[:-1]          # i-nchi nuqtadan keyin chap tomon
        right_cnt = onehot.sum(axis=0) - left_cnt
        nl = np.arange(1, n)
        nr = n - nl
        g_l = 1.0 - np.sum((left_cnt / nl[:, None]) ** 2, axis=1)
        g_r = 1.0 - np.sum((right_cnt / nr[:, None]) ** 2, axis=1)
        weighted = (nl * g_l + nr * g_r) / n
        valid = (xs[1:] > xs[:-1]) & (nl >= min_samples_leaf) & (nr >= min_samples_leaf)
        if not valid.any():
            continue
        weighted = np.where(valid, weighted, np.inf)
        i = int(np.argmin(weighted))
        gain = parent - weighted[i]
        if gain > best[0] + 1e-12:
            best = (gain, j, (xs[i] + xs[i + 1]) / 2.0)   # chegara — ikki qo'shni qiymat o'rtasi
    return best


class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features    # None | int | "sqrt"
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.n_classes_ = int(y.max()) + 1
        self.n_features_ = X.shape[1]
        self.rng_ = np.random.default_rng(self.random_state)
        self.importances_ = np.zeros(self.n_features_)
        self.tree_ = self._grow(X, y, depth=0)
        s = self.importances_.sum()
        if s > 0:
            self.importances_ /= s
        return self

    def _n_feats(self):
        if self.max_features is None:
            return self.n_features_
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(self.n_features_)))
        return int(self.max_features)

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=self.n_classes_)
        node = {"proba": counts / counts.sum()}
        if (len(y) < self.min_samples_split or counts.max() == len(y)
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node
        feats = self.rng_.choice(self.n_features_, self._n_feats(), replace=False)
        gain, j, thr = best_split(X, y, self.n_classes_, feats, self.min_samples_leaf)
        if j is None:
            return node
        mask = X[:, j] <= thr
        self.importances_[j] += gain * len(y)     # vaznroq (n bilan tortilgan) gain
        node.update(feature=j, thr=thr,
                    left=self._grow(X[mask], y[mask], depth + 1),
                    right=self._grow(X[~mask], y[~mask], depth + 1))
        return node

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        out = np.empty((len(X), self.n_classes_))
        for i, x in enumerate(X):
            node = self.tree_
            while "feature" in node:
                node = node["left"] if x[node["feature"]] <= node["thr"] else node["right"]
            out[i] = node["proba"]
        return out

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def depth(self):
        def d(n):
            return 0 if "feature" not in n else 1 + max(d(n["left"]), d(n["right"]))
        return d(self.tree_)


class RandomForest:
    """Bagging (bootstrap) + har bo'linishda tasodifiy belgilar to'plami."""

    def __init__(self, n_trees=50, max_depth=None, max_features="sqrt",
                 min_samples_leaf=1, random_state=0):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.random_state)
        n = len(y)
        self.n_classes_ = int(y.max()) + 1
        self.trees_, oob_masks = [], []
        for t in range(self.n_trees):
            idx = rng.integers(0, n, n)                  # almashtirish bilan tanlash
            oob = np.ones(n, bool)
            oob[idx] = False                             # tanlanmaganlar — out-of-bag
            tree = DecisionTree(self.max_depth, 2, self.min_samples_leaf,
                                self.max_features, random_state=int(rng.integers(1 << 30)))
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
            oob_masks.append(oob)
        # OOB bahosi: har nuqtani faqat uni ko'rmagan daraxtlar ovozi bilan baholaymiz
        votes = np.zeros((n, self.n_classes_))
        for tree, oob in zip(self.trees_, oob_masks):
            if oob.any():
                votes[oob] += tree.predict_proba(X[oob])
        seen = votes.sum(axis=1) > 0
        self.oob_score_ = float(np.mean(votes[seen].argmax(1) == y[seen]))
        self.importances_ = np.mean([t.importances_ for t in self.trees_], axis=0)
        return self

    def predict_proba(self, X):
        return np.mean([t.predict_proba(X) for t in self.trees_], axis=0)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
