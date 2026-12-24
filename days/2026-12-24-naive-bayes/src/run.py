"""Tajribalar va grafiklar. Ishga tushirish: cd src && python run.py"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, make_moons
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB as SkB, GaussianNB as SkG, MultinomialNB as SkM

from naive_bayes import BernoulliNB, GaussianNB, MultinomialNB

warnings.filterwarnings("ignore")
FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
SEED = 0
np.random.seed(SEED)

# 1) Gauss NB: ko'krak saratoni (30 belgi)
X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
mine, sk = GaussianNB().fit(Xtr, ytr), SkG().fit(Xtr, ytr)
print(f"[GaussNB cancer] mening: {mine.score(Xte, yte):.4f}  sklearn: {sk.score(Xte, yte):.4f}")
print(f"  max|proba farqi| = {np.abs(mine.predict_proba(Xte) - sk.predict_proba(Xte)).max():.2e}")

# 2) Multinomial va Bernoulli NB: digits (piksel intensivligi 0..16 — "sanoq" sifatida)
Xd, yd = load_digits(return_X_y=True)
Xtr_d, Xte_d, ytr_d, yte_d = train_test_split(Xd, yd, test_size=0.3, random_state=SEED, stratify=yd)
m_m, s_m = MultinomialNB(1.0).fit(Xtr_d, ytr_d), SkM(alpha=1.0).fit(Xtr_d, ytr_d)
m_b, s_b = BernoulliNB(1.0).fit(Xtr_d, ytr_d), SkB(alpha=1.0, binarize=0.0).fit(Xtr_d, ytr_d)
m_g = GaussianNB().fit(Xtr_d, ytr_d)
print(f"[digits] Multinomial mening {m_m.score(Xte_d, yte_d):.4f} sklearn {s_m.score(Xte_d, yte_d):.4f}")
print(f"[digits] Bernoulli   mening {m_b.score(Xte_d, yte_d):.4f} sklearn {s_b.score(Xte_d, yte_d):.4f}")
print(f"[digits] Gauss       mening {m_g.score(Xte_d, yte_d):.4f}")

# 3) Laplas tekislash (alpha) ta'siri — digits, Multinomial
alphas = [1e-10, 1e-3, 1e-2, 0.1, 0.5, 1, 2, 5, 10, 50]
accs = [MultinomialNB(a).fit(Xtr_d, ytr_d).score(Xte_d, yte_d) for a in alphas]
for a, s in zip(alphas, accs):
    print(f"  alpha={a:g}: {s:.4f}")

# 4) Mini spam korpusi: alpha=0 bo'lsa nol ehtimollik muammosi
spam = ["bepul yutuq bonus bepul", "bonus pul yutuq tez", "bepul pul oling tez", "yutuq oling bonus"]
ham = ["ertaga uchrashuv soat uchda", "hisobot tayyor uchrashuv ertaga", "soat uchda hisobot ko'rib chiqamiz", "tayyor hisobot yuboring"]
vocab = sorted({w for t in spam + ham for w in t.split()})
vec = lambda t: np.array([t.split().count(w) for w in vocab], float)
Xs = np.array([vec(t) for t in spam + ham]); ys = np.array([1] * 4 + [0] * 4)
test_text = vec("bepul uchrashuv yutuq")
for a in (1.0,):
    mm = MultinomialNB(a).fit(Xs, ys)
    print(f"[mini-korpus] 'bepul uchrashuv yutuq' P(spam)={mm.predict_proba(test_text[None])[0, 1]:.3f}")
with np.errstate(divide="ignore", invalid="ignore"):
    m0 = MultinomialNB(0.0).fit(Xs, ys)
    print(f"[mini-korpus] alpha=0: -inf log-ehtimollar soni = {int(np.isinf(m0.feature_log_prob_).sum())}, "
          f"test hujjat ballari = {m0._joint_log_likelihood(test_text[None])}  (0·(-inf) = nan)")

# 5) Underflow: ko'paytirish vs log
p = np.full(400, 1e-3)
print(f"[underflow] prod(p)={np.prod(p)} (nol!), sum(log p)={np.log(p).sum():.1f}")

# --- Grafiklar ---
# (a) qaror chegarasi: moons (belgilar bog'liq → NB cheklovi) va GaussNB
Xm, ym = make_moons(400, noise=0.25, random_state=SEED)
gm = GaussianNB().fit(Xm, ym)
xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
Z = gm.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
cs = ax.contourf(xx, yy, Z, levels=20, cmap="RdBu_r", alpha=0.7)
ax.contour(xx, yy, Z, levels=[0.5], colors="k")
ax.scatter(*Xm.T, c=ym, cmap="RdBu_r", edgecolor="k", s=14)
ax.set_title(f"GaussNB qaror chegarasi (moons), aniqlik={gm.score(Xm, ym):.3f}")
fig.colorbar(cs, label="P(sinf=1)"); fig.tight_layout(); fig.savefig(FIG / "qaror_chegarasi.png", dpi=130); plt.close(fig)

# (b) alpha ta'siri
fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.semilogx(alphas, accs, "o-"); ax.set_xlabel("alpha (Laplas tekislash)"); ax.set_ylabel("test aniqligi")
ax.set_title("Multinomial NB: alpha ta'siri (digits)"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "alpha_taasiri.png", dpi=130); plt.close(fig)

# (c) chalkashlik matritsasi (Multinomial, digits)
fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay.from_predictions(yte_d, m_m.predict(Xte_d), ax=ax, colorbar=False, cmap="Blues")
ax.set_title("MultinomialNB — digits chalkashlik matritsasi"); fig.tight_layout()
fig.savefig(FIG / "chalkashlik.png", dpi=130); plt.close(fig)

# (d) kalibrlash: NB ishonchi haddan oshiq (belgilar mustaqil emas)
pp = mine.predict_proba(Xte)[:, 1]
bins = np.linspace(0, 1, 11); idx = np.digitize(pp, bins) - 1
xs_, ys_ = [], []
for b in range(10):
    mk = idx == b
    if mk.sum() >= 3:
        xs_.append(pp[mk].mean()); ys_.append(yte[mk].mean())
fig, ax = plt.subplots(figsize=(4.8, 4.5))
ax.plot([0, 1], [0, 1], "k--", label="ideal"); ax.plot(xs_, ys_, "o-", label="GaussNB")
ax.set_xlabel("bashorat ehtimoli"); ax.set_ylabel("haqiqiy ulush"); ax.legend(); ax.set_title("Kalibrlash (cancer)")
fig.tight_layout(); fig.savefig(FIG / "kalibrlash.png", dpi=130); plt.close(fig)
print("grafiklar saqlandi")
