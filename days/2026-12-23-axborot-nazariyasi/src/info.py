"""Axborot nazariyasi asoslari (NumPy'da noldan).

Entropiya, kross-entropiya, KL-divergensiya, Jensen-Shannon, o'zaro axborot,
barqaror softmax/log-sum-exp va qaror daraxti uchun axborot yutug'i (information gain).
Hamma logarifmlar natural (nat), bit kerak bo'lsa base=2 beriladi.
"""
import numpy as np

EPS = 1e-12


def _log(x, base):
    return np.log(x) / (np.log(base) if base else 1.0)


def entropiya(p, base=None):
    """H(p) = -sum p log p.  0*log0 = 0 deb olinadi."""
    p = np.asarray(p, float)
    m = p > 0
    return float(-(p[m] * _log(p[m], base)).sum())


def kross_entropiya(p, q, base=None):
    """H(p, q) = -sum p log q.  q=0 bo'lgan joyda p>0 bo'lsa -> +inf."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] <= 0):
        return float("inf")
    return float(-(p[m] * _log(q[m], base)).sum())


def kl(p, q, base=None):
    """KL(p || q) = sum p log(p/q) = H(p,q) - H(p). Nosimmetrik!"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    if np.any(q[m] <= 0):
        return float("inf")
    return float((p[m] * _log(p[m] / q[m], base)).sum())


def js(p, q, base=None):
    """Jensen-Shannon: simmetrik, har doim chekli, [0, ln2]."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = 0.5 * (p + q)
    return 0.5 * kl(p, m, base) + 0.5 * kl(q, m, base)


def qoshma_dan_ozaro_axborot(joint, base=None):
    """I(X;Y) = KL(P(x,y) || P(x)P(y)), joint — 2D ehtimollik jadvali."""
    joint = np.asarray(joint, float)
    joint = joint / joint.sum()
    px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    return kl(joint.ravel(), (px @ py).ravel(), base)


def ozaro_axborot(x, y, base=None):
    """Diskret x, y massivlaridan o'zaro axborot (chastotalar orqali)."""
    xs, xi = np.unique(x, return_inverse=True)
    ys, yi = np.unique(y, return_inverse=True)
    J = np.zeros((len(xs), len(ys)))
    np.add.at(J, (xi, yi), 1)
    return qoshma_dan_ozaro_axborot(J, base)


def logsumexp(z, axis=-1):
    """log(sum exp z) ni siljitish bilan barqaror hisoblash."""
    z = np.asarray(z, float)
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def log_softmax(z):
    return z - logsumexp(z, -1)[..., None]


def softmax_ce(z, y):
    """Logitlar z (n,k) va butun sonli yorliqlar y uchun o'rtacha kross-entropiya.
    Barqaror: softmax'ni alohida hisoblab log olmaymiz, log_softmax ishlatamiz."""
    ls = log_softmax(np.asarray(z, float))
    return float(-ls[np.arange(len(y)), y].mean())


def naive_softmax_ce(z, y):
    """Barqaror BO'LMAGAN versiya — katta logitlarda nan beradi (xato namunasi)."""
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def sinf_entropiyasi(y, base=None):
    _, c = np.unique(y, return_counts=True)
    return entropiya(c / c.sum(), base)


def axborot_yutugi(y, mask, base=None):
    """Bo'linish (mask=True chap) uchun IG = H(y) - sum w_i H(y_i)."""
    n = len(y)
    nl = mask.sum()
    if nl == 0 or nl == n:
        return 0.0
    return sinf_entropiyasi(y, base) - nl / n * sinf_entropiyasi(y[mask], base) - (n - nl) / n * sinf_entropiyasi(y[~mask], base)


def eng_yaxshi_bolinish(X, y):
    """Barcha (belgi, chegara) bo'yicha IG ni maksimallashtiradi; (j, t, ig) qaytaradi."""
    best = (-1, None, -1.0)
    for j in range(X.shape[1]):
        vals = np.unique(X[:, j])
        for t in (vals[:-1] + vals[1:]) / 2:
            ig = axborot_yutugi(y, X[:, j] <= t)
            if ig > best[2] + 1e-12:
                best = (j, t, ig)
    return best
