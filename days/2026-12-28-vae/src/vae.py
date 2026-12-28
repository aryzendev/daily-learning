"""Autoenkoder (AE) va variatsion autoenkoder (VAE) — PyTorch, kichik MLP.

Ma'lumot: sklearn digits (8x8 = 64 piksel, qiymatlar [0,1] ga keltirilgan).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_data(seed=0):
    """digits -> [0,1], train/test bo'linishi (stratifikatsiya bilan)."""
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float32)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    return Xtr, Xte, ytr, yte


class AE(nn.Module):
    """Oddiy autoenkoder: x -> z -> x̂ (z deterministik)."""
    def __init__(self, d_in=64, d_z=2, h=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, d_z))
        self.dec = nn.Sequential(nn.Linear(d_z, h), nn.ReLU(), nn.Linear(h, d_in))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


class VAE(nn.Module):
    """VAE: enkoder q(z|x)=N(mu, diag(sigma^2)), dekoder p(x|z) — Bernoulli (logits)."""
    def __init__(self, d_in=64, d_z=2, h=128):
        super().__init__()
        self.d_z = d_z
        self.enc = nn.Sequential(nn.Linear(d_in, h), nn.ReLU())
        self.mu = nn.Linear(h, d_z)
        self.logvar = nn.Linear(h, d_z)   # log(sigma^2) — barqarorlik uchun
        self.dec = nn.Sequential(nn.Linear(d_z, h), nn.ReLU(), nn.Linear(h, d_in))

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    @staticmethod
    def reparameterize(mu, logvar, eps=None):
        """z = mu + sigma * eps, eps ~ N(0, I): tasodifiylik eps'ga o'tadi, gradient mu/sigma orqali oqadi."""
        if eps is None:
            eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.dec(z), mu, logvar

    @torch.no_grad()
    def sample(self, n, generator=None):
        """Prior N(0, I) dan z olib, dekoder orqali tasvir yaratadi."""
        z = torch.randn(n, self.d_z, generator=generator)
        return torch.sigmoid(self.dec(z))


def kl_gauss(mu, logvar):
    """KL( N(mu, sigma^2) || N(0, 1) ) yopiq formulasi, har bir namuna uchun (o'lchamlar bo'yicha yig'indi)."""
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)


def recon_bce(logits, x):
    """Bernoulli log-likelihood manfiysi, namuna bo'yicha yig'indi."""
    return F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=1)


def neg_elbo(logits, x, mu, logvar, beta=1.0):
    """-ELBO = rekonstruksiya + beta * KL (batch o'rtachasi)."""
    rec = recon_bce(logits, x)
    kl = kl_gauss(mu, logvar)
    return (rec + beta * kl).mean(), rec.mean(), kl.mean()


def train_ae(Xtr, d_z=2, epochs=150, lr=2e-3, bs=64, seed=0):
    torch.manual_seed(seed)
    m = AE(d_z=d_z)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    X = torch.tensor(Xtr); hist = []
    for _ in range(epochs):
        perm = torch.randperm(len(X)); tot = 0.0
        for i in range(0, len(X), bs):
            xb = X[perm[i:i + bs]]
            logits, _ = m(xb)
            loss = recon_bce(logits, xb).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        hist.append(tot / len(X))
    return m, hist


def train_vae(Xtr, d_z=2, beta=1.0, epochs=150, lr=2e-3, bs=64, seed=0):
    torch.manual_seed(seed)
    m = VAE(d_z=d_z)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    X = torch.tensor(Xtr); hist = []
    for _ in range(epochs):
        perm = torch.randperm(len(X)); tot = np.zeros(3)
        for i in range(0, len(X), bs):
            xb = X[perm[i:i + bs]]
            logits, mu, lv = m(xb)
            loss, rec, kl = neg_elbo(logits, xb, mu, lv, beta)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += np.array([loss.item(), rec.item(), kl.item()]) * len(xb)
        hist.append(tot / len(X))
    return m, np.array(hist)   # ustunlar: -ELBO, rekonstruksiya, KL


@torch.no_grad()
def recon_error(model, X, is_vae):
    """Test to'plamida o'rtacha kvadratik xato (MSE, piksel bo'yicha); VAE uchun z=mu."""
    X = torch.tensor(X)
    if is_vae:
        mu, _ = model.encode(X); out = torch.sigmoid(model.dec(mu))
    else:
        out = torch.sigmoid(model(X)[0])
    return F.mse_loss(out, X).item()


def recognizability(clf, imgs):
    """Tashqi sinfligich (haqiqiy raqamlarda o'qitilgan) yaratilgan tasvirlarga qanchalik ishonadi:
    o'rtacha max-ehtimol. Raqamga o'xshash tasvir -> yuqori; shovqin/aralash -> past."""
    p = clf.predict_proba(np.asarray(imgs))
    return float(p.max(axis=1).mean())


def class_coverage(clf, imgs, thr=0.03):
    """Yaratilgan namunalarda nechta raqam sinfi (>= thr ulush) uchraydi va sinf taqsimoti entropiyasi (maks. ln10=2.303)."""
    pred = clf.predict(np.asarray(imgs))
    p = np.bincount(pred, minlength=10) / len(pred)
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return int((p >= thr).sum()), ent
