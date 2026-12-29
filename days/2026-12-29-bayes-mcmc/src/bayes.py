"""Bayes chiziqli regressiyasi (yopiq yechim) va Metropolis-Hastings MCMC — NumPy'da noldan.

Model:  y = X w + eps,  eps ~ N(0, s2)   (shovqin dispersiyasi s2)
        prior:  w ~ N(0, t2 I)           (prior dispersiyasi t2)
"""
import numpy as np


def poly_features(x, degree):
    """[1, x, x^2, ..., x^degree] — polinomial belgilar matritsasi (n, degree+1)."""
    return np.vander(np.asarray(x, float), degree + 1, increasing=True)


def posterior_gauss(X, y, s2, t2):
    """Posterior N(m, S): S = (X'X/s2 + I/t2)^-1,  m = S X'y / s2.  (Konjugat holat.)"""
    d = X.shape[1]
    A = X.T @ X / s2 + np.eye(d) / t2          # aniqlik (precision) matritsasi
    S = np.linalg.inv(A)
    S = (S + S.T) / 2                           # sonli simmetriya
    m = S @ X.T @ y / s2
    return m, S


def predictive(Xs, m, S, s2):
    """Bashorat taqsimoti: o'rtacha Xs m, dispersiya = s2 + diag(Xs S Xs')."""
    mean = Xs @ m
    var = s2 + np.einsum("ij,jk,ik->i", Xs, S, Xs)
    return mean, var


def log_posterior(w, X, y, s2, t2):
    """log p(w|y) + const = -||y-Xw||^2/(2 s2) - ||w||^2/(2 t2)  (normallashtirilmagan)."""
    r = y - X @ w
    return -r @ r / (2 * s2) - w @ w / (2 * t2)


def log_evidence(X, y, s2, t2):
    """log p(y) = log N(y | 0, s2 I + t2 X X')  — marginal ehtimollik (evidence)."""
    n = len(y)
    C = s2 * np.eye(n) + t2 * X @ X.T
    sign, logdet = np.linalg.slogdet(C)
    return -0.5 * (n * np.log(2 * np.pi) + logdet + y @ np.linalg.solve(C, y))


def metropolis_hastings(logp, w0, n_steps, step, rng, n_warmup=0, adapt_every=100, adapt_cov=False):
    """Tasodifiy yurish Metropolis-Hastings.

    Taklif: w' = w + step * N(0, I). Qabul ehtimoli min(1, p(w')/p(w)).
    Warmup davrida `step` qabul darajasini ~0.25 ga yaqinlashtirish uchun sozlanadi
    (warmup keyin tashlab yuboriladi, shuning uchun zanjir to'g'ri qoladi).
    adapt_cov=True bo'lsa: warmup tugagach, warmup ikkinchi yarmidagi namunalar kovariatsiyasi
    bilan taklif "oqartiriladi": w' = w + step * L z, L L' = Cov (step ~ 2.38/sqrt(d)).
    Qaytaradi: (namunalar [n_steps, d], qabul darajasi, oxirgi step)
    """
    w = np.array(w0, float)
    lp = logp(w)
    d = len(w)
    out = np.empty((n_steps, d))
    L = np.eye(d)
    hist = []
    acc_win = 0
    acc_total = 0
    for t in range(n_warmup + n_steps):
        prop = w + step * (L @ rng.normal(size=d))
        lp_prop = logp(prop)
        if np.log(rng.uniform()) < lp_prop - lp:      # log-fazoda qabul qilish
            w, lp = prop, lp_prop
            acc_win += 1
            if t >= n_warmup:
                acc_total += 1
        if adapt_cov and n_warmup // 2 <= t < n_warmup:
            hist.append(w.copy())
        if adapt_cov and t == n_warmup - 1:               # kovariatsiyani qotirish
            C = np.cov(np.array(hist).T) + 1e-9 * np.eye(d)
            L = np.linalg.cholesky(C)
            step, acc_win = 2.38 / np.sqrt(d), 0
        elif t < n_warmup and (t + 1) % adapt_every == 0 and not (adapt_cov and t >= n_warmup // 2):
            rate = acc_win / adapt_every
            step *= np.exp(rate - 0.25)               # juda ko'p qabul -> step kattalashadi
            acc_win = 0
        if t >= n_warmup:
            out[t - n_warmup] = w
    return out, acc_total / n_steps, step


def autocorr_ess(x, max_lag=None):
    """Samarali tanlanma hajmi (ESS) — Geyer'ning oddiy musbat-juftlik qoidasi bilan."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    max_lag = max_lag or n // 3
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:max_lag] / (n * np.var(x) + 1e-300)
    s = 0.0
    for k in range(1, max_lag - 1, 2):
        pair = ac[k] + ac[k + 1]
        if pair < 0:
            break
        s += pair
    return n / (1 + 2 * s)


def gelman_rubin(chains):
    """R-hat: chains [m, n] bir parametr uchun. ~1.0 bo'lsa zanjirlar yaqinlashgan."""
    m, n = chains.shape
    W = chains.var(axis=1, ddof=1).mean()
    B = n * chains.mean(axis=1).var(ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / W)
