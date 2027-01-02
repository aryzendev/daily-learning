"""k-NN: brute-force va KD-daraxt NumPy'da noldan."""
import heapq
import numpy as np


def pairwise_dist(A, B, metric="euclidean"):
    """A (n,d), B (m,d) -> (n,m) masofalar matritsasi (vektorlashtirilgan)."""
    if metric == "euclidean":
        d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(d2, 0.0))  # manfiy yaxlitlash xatosini kesamiz
    if metric == "manhattan":
        return np.abs(A[:, None, :] - B[None, :, :]).sum(2)
    if metric == "cosine":
        An = A / np.linalg.norm(A, axis=1, keepdims=True)
        Bn = B / np.linalg.norm(B, axis=1, keepdims=True)
        return 1.0 - An @ Bn.T
    raise ValueError(metric)


class KNNClassifier:
    def __init__(self, k=5, metric="euclidean", weights="uniform"):
        self.k, self.metric, self.weights = k, metric, weights

    def fit(self, X, y):
        self.X_, self.classes_ = np.asarray(X, float), np.unique(y)
        self.y_ = np.searchsorted(self.classes_, y)  # 0..C-1
        return self

    def kneighbors(self, X):
        D = pairwise_dist(np.asarray(X, float), self.X_, self.metric)
        # argpartition: to'liq saralashdan arzon (O(n) har qator)
        idx = np.argpartition(D, self.k - 1, axis=1)[:, : self.k]
        d = np.take_along_axis(D, idx, 1)
        o = np.argsort(d, axis=1, kind="stable")
        return np.take_along_axis(d, o, 1), np.take_along_axis(idx, o, 1)

    def predict_proba(self, X):
        d, idx = self.kneighbors(X)
        if self.weights == "distance":
            w = 1.0 / np.maximum(d, 1e-12)
        else:
            w = np.ones_like(d)
        P = np.zeros((len(d), len(self.classes_)))
        for c in range(len(self.classes_)):
            P[:, c] = (w * (self.y_[idx] == c)).sum(1)
        return P / P.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]

    def score(self, X, y):
        return float((self.predict(X) == y).mean())


class KDTree:
    """Oddiy KD-daraxt (Evklid masofasi). Eng yaqin k qo'shnini kesib tashlash (pruning) bilan topadi."""

    def __init__(self, X, leaf_size=16):
        self.X = np.asarray(X, float)
        self.leaf_size = leaf_size
        self.n_dist = 0  # nechta masofa hisoblangani (tejamkorlik o'lchovi)
        self.root = self._build(np.arange(len(self.X)), 0)

    def _build(self, idx, depth):
        if len(idx) <= self.leaf_size:
            return ("leaf", idx)
        pts = self.X[idx]
        dim = int(np.argmax(pts.max(0) - pts.min(0)))  # eng keng o'lchov bo'yicha bo'lamiz
        order = idx[np.argsort(pts[:, dim], kind="stable")]
        mid = len(order) // 2
        split = self.X[order[mid], dim]
        return ("node", dim, split, self._build(order[:mid], depth + 1), self._build(order[mid:], depth + 1))

    def query(self, q, k):
        """Bitta q uchun (masofalar, indekslar) — masofa bo'yicha o'sish tartibida."""
        heap = []  # max-heap: (-masofa, indeks)

        def visit(node):
            if node[0] == "leaf":
                idx = node[1]
                d = np.sqrt(((self.X[idx] - q) ** 2).sum(1))
                self.n_dist += len(idx)
                for di, i in zip(d, idx):
                    if len(heap) < k:
                        heapq.heappush(heap, (-di, i))
                    elif di < -heap[0][0]:
                        heapq.heapreplace(heap, (-di, i))
                return
            _, dim, split, left, right = node
            diff = q[dim] - split
            near, far = (left, right) if diff < 0 else (right, left)
            visit(near)
            # uzoq shoxni faqat gipertekislik k-chi qo'shnidan yaqin bo'lsa ko'ramiz
            if len(heap) < k or abs(diff) < -heap[0][0]:
                visit(far)

        visit(self.root)
        res = sorted((-nd, i) for nd, i in heap)
        return np.array([r[0] for r in res]), np.array([r[1] for r in res])
