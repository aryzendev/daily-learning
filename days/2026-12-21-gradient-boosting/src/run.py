"""Tajribalar: gradient boosting noldan vs scikit-learn; lr/chuqurlik/overfitting; grafiklar."""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, make_friedman1
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from gboost import GBClassifier, GBRegressor

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
rng = np.random.RandomState(0)

# ---- 1. Regressiya: 1D demo (bosqichma-bosqich yaqinlashish) ----
x = np.sort(rng.uniform(-3, 3, 120))
y1 = np.sin(x) + 0.2 * rng.randn(120)
X1 = x[:, None]
grid = np.linspace(-3, 3, 300)[:, None]
fig, ax = plt.subplots(1, 4, figsize=(14, 3.2), sharey=True)
for a, m in zip(ax, [1, 3, 10, 100]):
    g = GBRegressor(n_estimators=m, lr=0.3, max_depth=2).fit(X1, y1)
    a.scatter(x, y1, s=8, c="gray")
    a.plot(grid, g.predict(grid), "r", lw=2)
    a.set_title(f"{m} ta daraxt")
fig.tight_layout(); fig.savefig(FIG / "bosqichlar_1d.png", dpi=130); plt.close(fig)

# ---- 2. Noldan vs sklearn (Friedman1 regressiya) ----
X, y = make_friedman1(600, noise=1.0, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
t = time.time()
mine = GBRegressor(100, 0.1, 3).fit(Xtr, ytr)
t_mine = time.time() - t
sk = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3,
                               random_state=0).fit(Xtr, ytr)
pm, ps = mine.predict(Xte), sk.predict(Xte)
rm = lambda p: np.sqrt(np.mean((yte - p) ** 2))
print(f"REG  RMSE noldan={rm(pm):.4f} sklearn={rm(ps):.4f} | |farq| o'rtacha={np.mean(np.abs(pm-ps)):.5f} corr={np.corrcoef(pm,ps)[0,1]:.5f} | vaqt={t_mine:.1f}s")
print(f"REG  train MSE: {mine.train_loss[0]:.2f} -> {mine.train_loss[-1]:.2f}")

# ---- 3. Learning rate va chuqurlik: test xatosi bosqichlar bo'yicha ----
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for lr in [1.0, 0.3, 0.1, 0.03]:
    g = GBRegressor(200, lr, 3).fit(Xtr, ytr)
    curve = [np.sqrt(np.mean((yte - p) ** 2)) for p in g.staged_predict(Xte)]
    ax[0].plot(curve, label=f"lr={lr}")
    print(f"LR   lr={lr}: min test RMSE={min(curve):.3f} (bosqich {int(np.argmin(curve))+1}), oxirgi={curve[-1]:.3f}")
ax[0].set(xlabel="daraxtlar soni", ylabel="test RMSE", title="Learning rate ta'siri"); ax[0].legend()
for d in [1, 2, 3, 5]:
    g = GBRegressor(150, 0.1, d).fit(Xtr, ytr)
    curve = [np.sqrt(np.mean((yte - p) ** 2)) for p in g.staged_predict(Xte)]
    ax[1].plot(curve, label=f"max_depth={d}")
    print(f"DEPTH d={d}: min test RMSE={min(curve):.3f}, oxirgi={curve[-1]:.3f}")
ax[1].set(xlabel="daraxtlar soni", ylabel="test RMSE", title="Daraxt chuqurligi ta'siri"); ax[1].legend()
fig.tight_layout(); fig.savefig(FIG / "lr_va_chuqurlik.png", dpi=130); plt.close(fig)

# ---- 4. Klassifikatsiya: breast cancer ----
Xc, yc = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.3, random_state=0, stratify=yc)
t = time.time()
cm = GBClassifier(100, 0.1, 3).fit(Xtr, ytr)
t_c = time.time() - t
cs = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                random_state=0).fit(Xtr, ytr)
pm, ps = cm.predict_proba(Xte)[:, 1], cs.predict_proba(Xte)[:, 1]
print(f"CLS  acc noldan={np.mean(cm.predict(Xte)==yte):.4f} sklearn={cs.score(Xte,yte):.4f} | AUC noldan={roc_auc_score(yte,pm):.4f} sklearn={roc_auc_score(yte,ps):.4f}")
print(f"CLS  |p farq| o'rtacha={np.mean(np.abs(pm-ps)):.5f}, bashorat mosligi={np.mean(cm.predict(Xte)==cs.predict(Xte)):.4f}, loss {cm.train_loss[0]:.3f}->{cm.train_loss[-1]:.4f}, vaqt={t_c:.1f}s")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(cm.train_loss); ax[0].set(xlabel="daraxtlar soni", ylabel="train log-loss", title="Log-loss kamayishi")
ax[1].scatter(ps, pm, s=10); ax[1].plot([0, 1], [0, 1], "r--")
ax[1].set(xlabel="sklearn P(y=1)", ylabel="noldan P(y=1)", title="Ehtimolliklar mosligi")
fig.tight_layout(); fig.savefig(FIG / "klassifikatsiya.png", dpi=130); plt.close(fig)
