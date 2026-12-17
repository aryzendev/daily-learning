"""Tajribalar va grafiklar: python src/run.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Lasso, LogisticRegression, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mle_map import *  # noqa

FIG = Path(__file__).resolve().parents[1] / "figures"
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

# 1. Tanga: prior ta'siri
k, n, a, b = 3, 4, 5.0, 5.0
p = np.linspace(0.001, 0.999, 500)
def norm(v):
    return v / np.trapezoid(v, p)
lik = norm(p**k * (1 - p) ** (n - k))
pri = norm(p ** (a - 1) * (1 - p) ** (b - 1))
post = norm(np.exp(tanga_log_posterior(p, k, n, a, b)))
plt.figure(figsize=(7, 4))
plt.plot(p, lik, label=f"likelihood (MLE={tanga_mle(k,n):.2f})")
plt.plot(p, pri, label="prior Beta(5,5)")
plt.plot(p, post, label=f"posterior (MAP={tanga_map(k,n,a,b):.2f})", lw=2.5)
plt.xlabel("p (tanga gerbi chiqish ehtimoli)"); plt.ylabel("zichlik"); plt.legend(); plt.title("4 tashlashda 3 gerb: prior MLE'ni tortadi")
plt.tight_layout(); plt.savefig(FIG / "tanga.png", dpi=130); plt.close()
print(f"Tanga: MLE={tanga_mle(k,n):.3f}, MAP={tanga_map(k,n,a,b):.3f}")

# 2. Ridge = MAP: lambda bo'yicha yo'l, sklearn bilan solishtirish
n_, d = 40, 8
X = rng.normal(size=(n_, d))
wt = np.array([3, -2, 1.5, 0, 0, 0.5, 0, 0.0])
y = X @ wt + rng.normal(scale=2.0, size=n_)
s2 = 4.0
taus = np.logspace(-2, 2, 40)
path, maxdiff = [], 0.0
for t2 in taus:
    w = map_gauss_prior(X, y, s2, t2)
    sk = Ridge(alpha=s2 / t2, fit_intercept=False).fit(X, y).coef_
    maxdiff = max(maxdiff, np.abs(w - sk).max())
    path.append(w)
path = np.array(path)
plt.figure(figsize=(7, 4))
plt.semilogx(taus, path)
plt.axhline(0, c="k", lw=.5)
plt.xlabel("prior dispersiyasi τ² (kattaroq = kuchsizroq prior)"); plt.ylabel("w koeffitsientlari")
plt.title("Gauss prior (MAP) = Ridge: τ² kichik bo'lsa w → 0"); plt.tight_layout(); plt.savefig(FIG / "ridge_map.png", dpi=130); plt.close()
w_mle = mle_chiziqli(X, y)
print(f"Ridge(MAP) vs sklearn Ridge: maks farq = {maxdiff:.2e}")
print(f"||w_MLE||={np.linalg.norm(w_mle):.3f}, ||w_MAP(tau2=0.5)||={np.linalg.norm(map_gauss_prior(X,y,s2,0.5)):.3f}")

# 3. Laplas prior = Lasso: sparsity
alpha = 0.4
w_l = lasso_ista(X, y, alpha, steps=30000)
sk_l = Lasso(alpha=alpha, fit_intercept=False, tol=1e-12, max_iter=200000).fit(X, y).coef_
w_r = map_gauss_prior(X, y, s2, 0.5)
print(f"Lasso(ISTA) vs sklearn: maks farq = {np.abs(w_l-sk_l).max():.2e}; nol koeffitsientlar: {(np.abs(w_l)<1e-8).sum()}/{d}")
x = np.arange(d); wd = 0.2
plt.figure(figsize=(8, 4))
plt.bar(x - 1.5*wd, wt, wd, label="haqiqiy"); plt.bar(x - .5*wd, w_mle, wd, label="MLE (OLS)")
plt.bar(x + .5*wd, w_r, wd, label="MAP Gauss (Ridge)"); plt.bar(x + 1.5*wd, w_l, wd, label="MAP Laplas (Lasso)")
plt.xlabel("koeffitsient indeksi"); plt.legend(fontsize=8); plt.title("Prior turi yechimni belgilaydi: Laplas → aniq nollar")
plt.tight_layout(); plt.savefig(FIG / "lasso_map.png", dpi=130); plt.close()

# 4. Logistik: MLE va MAP, sklearn bilan; kam ma'lumotda MAP yaxshiroq
def make(m, seed):
    r = np.random.default_rng(seed)
    Xm = r.normal(size=(m, 10)); wtrue = np.r_[2, -2, 1, np.zeros(7)]
    return Xm, (r.random(m) < sigmoid(Xm @ wtrue)).astype(float)
Xte, yte = make(5000, 999)
sizes = [15, 20, 30, 50, 100, 200]
acc_mle, acc_map = [], []
for m in sizes:
    am, ap = [], []
    for s in range(20):
        Xt, yt = make(m, s)
        # MLE: to'liq yaqinlashtiriladi (ayrilgan holatda w o'sadi — bu MLE muammosi)
        wm = logreg_map(Xt, yt, steps=3000); wp = logreg_map(Xt, yt, tau2=1.0, steps=3000)
        am.append(((Xte @ wm > 0) == yte).mean()); ap.append(((Xte @ wp > 0) == yte).mean())
    acc_mle.append(np.mean(am)); acc_map.append(np.mean(ap))
plt.figure(figsize=(7, 4))
plt.semilogx(sizes, acc_mle, "o-", label="MLE (priorsiz)"); plt.semilogx(sizes, acc_map, "s-", label="MAP (Gauss prior, τ²=1)")
plt.xlabel("o'quv namunalari soni"); plt.ylabel("test aniqligi (20 takror o'rtachasi)"); plt.legend(); plt.title("Ma'lumot kam bo'lganda prior yordam beradi")
plt.tight_layout(); plt.savefig(FIG / "logreg_mle_map.png", dpi=130); plt.close()
for m, x1, x2 in zip(sizes, acc_mle, acc_map):
    print(f"n={m:4d}: MLE acc={x1:.3f}  MAP acc={x2:.3f}")

# solishtirma: MAP logreg vs sklearn
Xl, yl = make(300, 7)
wl = logreg_map(Xl, yl, tau2=2.0, steps=20000)
skl = LogisticRegression(C=2.0, fit_intercept=False, tol=1e-12, max_iter=10000).fit(Xl, yl).coef_[0]
print(f"LogReg MAP vs sklearn: maks farq = {np.abs(wl-skl).max():.2e}")
