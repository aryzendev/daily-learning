"""Tajribalar va grafiklar (~5 soniya). Natijalar results.json ga ham yoziladi."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from info import *  # noqa

FIG = Path(__file__).resolve().parents[1] / "figures"
res = {}

# 1) Bernulli entropiyasi va kross-entropiya minimumi q = p da
p = np.linspace(1e-4, 1 - 1e-4, 400)
H = [entropiya([a, 1 - a], 2) for a in p]
gini = 2 * p * (1 - p)
P0 = 0.3
ce = [kross_entropiya([P0, 1 - P0], [q, 1 - q], 2) for q in p]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(p, H, label="entropiya H (bit)")
ax[0].plot(p, 2 * gini, "--", label="Gini × 2 (shkalalash)")
ax[0].set(xlabel="P(sinf=1)", title="Aralashganlik o'lchovlari")
ax[0].legend()
ax[1].plot(p, ce, label=f"H(p,q), p=0.3")
ax[1].axhline(entropiya([P0, 1 - P0], 2), color="gray", ls=":", label="H(p)")
ax[1].axvline(P0, color="r", ls="--", label="q = p")
ax[1].set(xlabel="q", title="Kross-entropiya minimumi q = p da", ylim=(0, 5))
ax[1].legend()
fig.tight_layout(); fig.savefig(FIG / "entropiya_kross.png", dpi=130); plt.close(fig)
res["H_bernoulli_0.3_bit"] = entropiya([0.3, 0.7], 2)
res["CE_min_q_eq_p"] = float(p[np.argmin(ce)])

# 2) To'g'ri va teskari KL: ikki cho'qqili p ni bitta Gauss q bilan yaqinlashtirish
x = np.linspace(-10, 10, 2001); dx = x[1] - x[0]
g = lambda m, s: np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
pt = 0.5 * g(-3, 0.8) + 0.5 * g(3, 0.8); pt = pt / (pt.sum() * dx)
best = {"fwd": (np.inf, None), "rev": (np.inf, None)}
for m in np.linspace(-5, 5, 101):
    for s in np.linspace(0.4, 6, 57):
        q = g(m, s); q = q / (q.sum() * dx) + 1e-300
        mk = pt > 1e-12
        f = float((pt[mk] * np.log(pt[mk] / q[mk])).sum() * dx)       # KL(p||q)
        mq = q > 1e-12
        r = float((q[mq] * np.log(q[mq] / np.maximum(pt[mq], 1e-300))).sum() * dx)  # KL(q||p)
        if f < best["fwd"][0]: best["fwd"] = (f, (m, s))
        if r < best["rev"][0]: best["rev"] = (r, (m, s))
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.fill_between(x, pt, alpha=0.3, label="haqiqiy p (ikki cho'qqi)")
ax.plot(x, g(*best["fwd"][1]), label=f"KL(p‖q) min: m={best['fwd'][1][0]:.1f}, s={best['fwd'][1][1]:.2f}")
ax.plot(x, g(*best["rev"][1]), label=f"KL(q‖p) min: m={best['rev'][1][0]:.1f}, s={best['rev'][1][1]:.2f}")
ax.legend(fontsize=8); ax.set_title("KL nosimmetrik: o'rtalashtiruvchi va cho'qqi tanlovchi")
fig.tight_layout(); fig.savefig(FIG / "kl_tomonlari.png", dpi=130); plt.close(fig)
res["forward_KL_fit(m,s)"] = [float(v) for v in best["fwd"][1]]
res["reverse_KL_fit(m,s)"] = [float(v) for v in best["rev"][1]]

# 3) Softmax CE barqarorligi
r = np.random.default_rng(0)
z0 = r.normal(size=(200, 5)); y = r.integers(0, 5, 200)
scales = np.array([1, 10, 50, 100, 300, 800, 1500])
import warnings
warnings.filterwarnings("ignore")
naive = [naive_softmax_ce(z0 * s, y) for s in scales]
stab = [softmax_ce(z0 * s, y) for s in scales]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(scales, stab, "o-", label="barqaror (log-softmax)")
ax.plot(scales, np.where(np.isfinite(naive), naive, np.nan), "s--", label="oddiy (nan/inf bo'lganda uziladi)")
ax.set(xscale="log", xlabel="logitlar masshtabi", ylabel="kross-entropiya"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "softmax_barqarorlik.png", dpi=130); plt.close(fig)
res["naive_finite_scales"] = [int(s) for s, v in zip(scales, naive) if np.isfinite(v)]
res["stable_all_finite"] = bool(np.all(np.isfinite(stab)))

# 4) digits: har bir piksel va raqam yorlig'i orasidagi o'zaro axborot
d = load_digits()
Xb = (d.data > 7).astype(int)
mi = np.array([ozaro_axborot(Xb[:, j], d.target) for j in range(64)])
from sklearn.metrics import mutual_info_score
assert np.allclose(mi, [mutual_info_score(Xb[:, j], d.target) for j in range(64)])
fig, ax = plt.subplots(figsize=(4.8, 4.2))
im = ax.imshow(mi.reshape(8, 8), cmap="viridis"); plt.colorbar(im, label="I(piksel; raqam), nat")
ax.set_title("Qaysi piksellar raqamni ko'proq 'aytadi'")
fig.tight_layout(); fig.savefig(FIG / "ozaro_axborot_digits.png", dpi=130); plt.close(fig)
res["MI_max_nat"] = float(mi.max()); res["MI_min_nat"] = float(mi.min())
res["H_label_nat"] = sinf_entropiyasi(d.target)
res["top3_pixels"] = [int(i) for i in np.argsort(-mi)[:3]]

# 5) CE = H + KL: logistik model emperik taqsimotga yaqinlashganda
yb = (d.target % 2).astype(float)
Xs = (d.data - d.data.mean(0)) / (d.data.std(0) + 1e-9)
w = np.zeros(64); b = 0.0; hist = []
for _ in range(300):
    pr = 1 / (1 + np.exp(-(Xs @ w + b)))
    hist.append(-np.mean(yb * np.log(pr + 1e-12) + (1 - yb) * np.log(1 - pr + 1e-12)))
    w -= 0.1 * Xs.T @ (pr - yb) / len(yb) + 0.001 * w; b -= 0.1 * (pr - yb).mean()
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(hist); ax.axhline(0, color="gray", ls=":", label="H(emperik) = 0 (qat'iy yorliqlar)")
ax.set(xlabel="iteratsiya", ylabel="kross-entropiya = KL", title="Kross-entropiyani kamaytirish = KL ni kamaytirish")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "ce_kamayishi.png", dpi=130); plt.close(fig)
res["CE_boshi"] = float(hist[0]); res["CE_oxiri"] = float(hist[-1])
res["CE_boshi_ln2"] = float(np.log(2))

json.dump(res, open(Path(__file__).resolve().parents[1] / "results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
