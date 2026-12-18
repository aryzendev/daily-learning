"""k-means (Lloyd algoritmi) va k-means++ NumPy'da noldan; silhouette koeffitsiyenti."""
import numpy as np


def sqdist(X, C):
    """Har bir nuqta va har bir markaz orasidagi kvadrat masofa: (n, k)."""
    return (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]


def init_random(X, k, rng):
    """Tasodifiy k ta nuqtani markaz qilib olish."""
    return X[rng.choice(len(X), k, replace=False)].copy()


def init_kmeanspp(X, k, rng):
    """k-means++: keyingi markaz mavjud markazlargacha masofa kvadratiga mutanosib ehtimol bilan tanlanadi."""
    C = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = np.maximum(sqdist(X, np.array(C)).min(1), 0)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(C)


class KMeans:
    def __init__(self, k, init="kmeans++", n_init=10, max_iter=300, tol=1e-6, seed=0):
        self.k, self.init, self.n_init = k, init, n_init
        self.max_iter, self.tol, self.seed = max_iter, tol, seed

    def _run(self, X, rng):
        C = (init_kmeanspp if self.init == "kmeans++" else init_random)(X, self.k, rng)
        history = []
        for it in range(self.max_iter):
            lab = sqdist(X, C).argmin(1)                      # 1) tayinlash qadami
            inertia = ((X - C[lab]) ** 2).sum()
            history.append(inertia)
            newC = C.copy()
            for j in range(self.k):                           # 2) markazni yangilash
                m = lab == j
                if m.any():
                    newC[j] = X[m].mean(0)
                else:                                         # bo'sh klaster: eng uzoq nuqtaga ko'chiramiz
                    newC[j] = X[sqdist(X, C).min(1).argmax()]
            shift = ((newC - C) ** 2).sum()
            C = newC
            if shift <= self.tol:
                break
        lab = sqdist(X, C).argmin(1)
        inertia = ((X - C[lab]) ** 2).sum()
        return C, lab, inertia, history

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            r = self._run(X, rng)
            if best is None or r[2] < best[2]:
                best = r
        self.centers_, self.labels_, self.inertia_, self.history_ = best
        return self

    def predict(self, X):
        return sqdist(X, self.centers_).argmin(1)


def silhouette(X, lab):
    """Silhouette: s = (b - a) / max(a, b); a — o'z klasteridagi o'rtacha masofa, b — eng yaqin boshqa klasterga."""
    D = np.sqrt(np.maximum(sqdist(X, X), 0))
    ks = np.unique(lab)
    s = np.zeros(len(X))
    for i in range(len(X)):
        same = lab == lab[i]
        if same.sum() == 1:
            continue                                          # yagona nuqta: s = 0
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == k].mean() for k in ks if k != lab[i])
        s[i] = (b - a) / max(a, b)
    return s.mean()
