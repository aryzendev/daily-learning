"""Naive Bayes noldan (NumPy): Gauss, Multinomial va Bernoulli variantlari.

Asosiy g'oya: P(c|x) ∝ P(c) · Π_j P(x_j|c)  ("sodda" — belgilar sinf ichida mustaqil deb olinadi).
Hamma hisob logarifm fazosida (log-sum-exp) — underflow bo'lmasligi uchun.
"""
import numpy as np


def logsumexp(a, axis=1):
    """Barqaror log(sum(exp(a))): maksimumni ayirib olamiz."""
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class _Base:
    def predict_log_proba(self, X):
        jll = self._joint_log_likelihood(X)          # log P(c) + log P(x|c)
        return jll - logsumexp(jll)[:, None]         # normallashtirish (Bayes maxraji)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))

    def _prior(self, y):
        self.classes_, yi = np.unique(y, return_inverse=True)
        counts = np.bincount(yi, minlength=len(self.classes_))
        self.class_log_prior_ = np.log(counts / counts.sum())
        return yi


class GaussianNB(_Base):
    """Har bir (sinf, belgi) uchun normal taqsimot N(mu, var). var_smoothing — barqarorlik uchun."""

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        yi = self._prior(y)
        k, d = len(self.classes_), X.shape[1]
        self.theta_, self.var_ = np.zeros((k, d)), np.zeros((k, d))
        for c in range(k):
            Xc = X[yi == c]
            self.theta_[c] = Xc.mean(0)
            self.var_[c] = Xc.var(0)
        # sklearn kabi: eng katta dispersiyaning ulushi qo'shiladi
        self.var_ += self.var_smoothing * X.var(0).max()
        return self

    def _joint_log_likelihood(self, X):
        out = []
        for c in range(len(self.classes_)):
            ll = -0.5 * np.sum(np.log(2 * np.pi * self.var_[c]) + (X - self.theta_[c]) ** 2 / self.var_[c], axis=1)
            out.append(self.class_log_prior_[c] + ll)
        return np.stack(out, axis=1)


class MultinomialNB(_Base):
    """Sanoqlar (so'z soni) uchun. Laplas tekislash: (N_cj + alpha) / (N_c + alpha·d)."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        yi = self._prior(y)
        k, d = len(self.classes_), X.shape[1]
        counts = np.zeros((k, d))
        for c in range(k):
            counts[c] = X[yi == c].sum(0)
        sm = counts + self.alpha
        self.feature_log_prob_ = np.log(sm) - np.log(sm.sum(1, keepdims=True))
        return self

    def _joint_log_likelihood(self, X):
        return X @ self.feature_log_prob_.T + self.class_log_prior_


class BernoulliNB(_Base):
    """Ikkilik belgilar (so'z bor/yo'q). Yo'q bo'lishi ham dalil: log(1-p) hissa qo'shadi."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        yi = self._prior(y)
        k, d = len(self.classes_), X.shape[1]
        p = np.zeros((k, d))
        for c in range(k):
            Xc = (X[yi == c] > 0).astype(float)   # avval ikkilikka o'tkazamiz
            p[c] = (Xc.sum(0) + self.alpha) / (len(Xc) + 2 * self.alpha)
        self.logp_, self.log1mp_ = np.log(p), np.log(1 - p)
        return self

    def _joint_log_likelihood(self, X):
        Xb = (X > 0).astype(float)
        return Xb @ (self.logp_ - self.log1mp_).T + self.log1mp_.sum(1) + self.class_log_prior_
