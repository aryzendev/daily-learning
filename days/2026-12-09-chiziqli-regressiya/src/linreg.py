"""Chiziqli regressiya — NumPy'da noldan.

Uch usul: normal tenglama, gradient tushish (gradient descent) va Ridge (L2).
"""
import numpy as np


def bias_qosh(X):
    """X ga birlardan iborat ustun qo'shadi (bias / intercept uchun)."""
    return np.hstack([np.ones((X.shape[0], 1)), X])


class Standartlash:
    """Z-score normallashtirish. Faqat TRAIN'da o'rganiladi (data leakage'dan saqlanish)."""

    def fit(self, X):
        self.mu = X.mean(axis=0)
        self.sigma = X.std(axis=0) + 1e-12
        return self

    def transform(self, X):
        return (X - self.mu) / self.sigma


class ChiziqliRegressiya:
    def __init__(self, usul="normal", lr=0.1, epochs=2000, alpha=0.0):
        self.usul = usul      # "normal" yoki "gd"
        self.lr = lr          # o'rganish tezligi (learning rate)
        self.epochs = epochs
        self.alpha = alpha    # L2 regulyarizatsiya kuchi (bias jazolanmaydi)
        self.loss_tarixi = []

    def fit(self, X, y):
        A = bias_qosh(X)
        n, d = A.shape
        R = np.eye(d) * self.alpha
        R[0, 0] = 0.0  # bias'ni regulyarizatsiya qilmaymiz
        if self.usul == "normal":
            # (AᵀA + αR) w = Aᵀy  -> chiziqli tizim sifatida yechamiz (inv emas — barqarorroq)
            self.w = np.linalg.solve(A.T @ A + n * R, A.T @ y)
        else:
            self.w = np.zeros(d)
            for _ in range(self.epochs):
                xato = A @ self.w - y
                self.loss_tarixi.append(0.5 * np.mean(xato ** 2))
                grad = A.T @ xato / n + R @ self.w
                self.w -= self.lr * grad
        return self

    def predict(self, X):
        return bias_qosh(X) @ self.w


def mse(y, yhat):
    return float(np.mean((y - yhat) ** 2))


def r2(y, yhat):
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))
