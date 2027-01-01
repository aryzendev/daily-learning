"""Nomutanosib sinflar (imbalanced classes) uchun yordamchilar — hammasi NumPy'da noldan.

Ichida: sintetik firibgarlik ma'lumoti, PR/ROC egri chiziqlari, average precision,
tasodifiy oversampling, SMOTE, xarajatga asoslangan chegara tanlash, kalibratsiya.
"""
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- ma'lumot
def make_fraud_data(n=20000, seed=0):
    """Karta tranzaksiyalari: firibgarlik ulushi ~1%. Ustunlar ataylab turli masshtabda."""
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(3.5, 1.0, n)                 # summa
    hour = rng.integers(0, 24, n).astype(float)         # soat
    tx24 = rng.poisson(2.0, n).astype(float)            # oxirgi 24 soatdagi tranzaksiyalar
    dist = rng.exponential(15.0, n)                     # uydan masofa (km)
    foreign = (rng.random(n) < 0.08).astype(float)      # chet elda
    night = ((hour < 5) | (hour > 22)).astype(float)
    z = (-13.0 + 1.3 * np.log(amount) + 2.0 * night + 0.35 * tx24
         + 0.05 * dist + 2.4 * foreign)
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p).astype(int)
    X = pd.DataFrame({"log_amount": np.log(amount), "night": night, "tx24": tx24,
                      "dist": dist, "foreign": foreign})
    return X, y


# ---------------------------------------------------------------- metrikalar
def roc_auc(y, s):
    """ROC-AUC = P(musbat skori > manfiy skori) (Mann–Whitney), teng skorlar uchun 1/2."""
    y = np.asarray(y); s = np.asarray(s, float)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); 
    # o'rtacha rang (tie'lar uchun)
    ss = s[order]; r = np.arange(1, len(s) + 1, dtype=float)
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        r[i:j + 1] = r[i:j + 1].mean(); i = j + 1
    ranks[order] = r
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def precision_recall_curve(y, s):
    """Chegara kamayib borgan sari (precision, recall, threshold) — bir xil skorlar guruhlanadi."""
    y = np.asarray(y); s = np.asarray(s, float)
    order = np.argsort(-s, kind="mergesort")
    y_s, s_s = y[order], s[order]
    tp = np.cumsum(y_s); fp = np.cumsum(1 - y_s)
    last = np.r_[np.where(np.diff(s_s) != 0)[0], len(s_s) - 1]   # har bir noyob skorning oxirgi indeksi
    tp, fp = tp[last], fp[last]
    return tp / (tp + fp), tp / y.sum(), s_s[last]


def average_precision(y, s):
    """AP = sum_k (R_k - R_{k-1}) * P_k (sklearn ta'rifi, interpolyatsiyasiz)."""
    p, r, _ = precision_recall_curve(y, s)
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


def prf_at(y, s, thr):
    pred = (s >= thr).astype(int); y = np.asarray(y)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1, tp, fp, fn


# ---------------------------------------------------------------- resampling
def random_oversample(X, y, seed=0):
    """Ozchilik sinfini (y=1) takrorlab, sinflarni tenglashtiradi. Faqat TRAIN'da ishlating!"""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float); y = np.asarray(y)
    i1 = np.where(y == 1)[0]; i0 = np.where(y == 0)[0]
    extra = rng.choice(i1, len(i0) - len(i1), replace=True)
    idx = np.r_[np.arange(len(y)), extra]
    return X[idx], y[idx]


def smote(X, y, k=5, seed=0):
    """SMOTE: musbat nuqta va uning k qo'shnisi orasidagi kesmada yangi sintetik nuqta yaratadi.

    x_yangi = x_i + u * (x_nn - x_i),  u ~ U(0,1)
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float); y = np.asarray(y)
    P = X[y == 1]; n_new = int((y == 0).sum() - len(P))
    k = min(k, len(P) - 1)                                # musbatlar k+1 dan kam bo'lsa
    d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nn = np.argsort(d2, axis=1)[:, :k]                    # har bir nuqtaning k eng yaqin qo'shnisi
    base = rng.integers(0, len(P), n_new)
    nb = nn[base, rng.integers(0, k, n_new)]
    u = rng.random((n_new, 1))
    new = P[base] + u * (P[nb] - P[base])
    return np.vstack([X, new]), np.r_[y, np.ones(n_new, int)]


# ---------------------------------------------------------------- xarajat va chegara
def expected_cost(y, s, thr, c_fp=1.0, c_fn=50.0):
    """Jami xarajat: har bir noto'g'ri signal c_fp, har bir o'tkazib yuborilgan firibgarlik c_fn."""
    _, _, _, tp, fp, fn = prf_at(y, s, thr)
    return c_fp * fp + c_fn * fn


def best_threshold(y, s, c_fp=1.0, c_fn=50.0):
    """Validatsiyada jami xarajatni minimallashtiruvchi chegara."""
    cands = np.unique(np.quantile(s, np.linspace(0.5, 0.9995, 400)))
    costs = [expected_cost(y, s, t, c_fp, c_fn) for t in cands]
    return float(cands[int(np.argmin(costs))])


# ---------------------------------------------------------------- kalibratsiya
def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def reliability(y, p, bins=10):
    """Kvantil qutilar bo'yicha (o'rtacha bashorat, haqiqiy ulush)."""
    y = np.asarray(y); p = np.asarray(p)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    ids = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    mp = [p[ids == b].mean() for b in range(len(edges) - 1) if (ids == b).any()]
    fy = [y[ids == b].mean() for b in range(len(edges) - 1) if (ids == b).any()]
    return np.array(mp), np.array(fy)
