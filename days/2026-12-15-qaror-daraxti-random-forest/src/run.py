"""Tajribalar: daraxt chuqurligi, overfitting, forest, sklearn bilan solishtirish."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from tree import DecisionTree, RandomForest

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
SEED = 42
res = {}


def boundary(ax, model, X, y, title):
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - .5, X[:, 0].max() + .5, 200),
                         np.linspace(X[:, 1].min() - .5, X[:, 1].max() + .5, 200))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=.25, cmap="coolwarm")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=18)
    ax.set_title(title, fontsize=10)


# 1) Moons: chuqurlik va overfitting ---------------------------------------
X, y = make_moons(400, noise=0.3, random_state=SEED)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
depths = list(range(1, 13))
tr_acc, te_acc = [], []
for d in depths:
    t = DecisionTree(max_depth=d).fit(Xtr, ytr)
    tr_acc.append(np.mean(t.predict(Xtr) == ytr))
    te_acc.append(np.mean(t.predict(Xte) == yte))
res["moons_best_depth"] = depths[int(np.argmax(te_acc))]
res["moons_depth_none_train"] = tr_acc[-1]
res["moons_depth_none_test"] = te_acc[-1]
res["moons_best_test"] = max(te_acc)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(depths, tr_acc, "o-", label="train")
ax.plot(depths, te_acc, "s-", label="test")
ax.set_xlabel("max_depth"); ax.set_ylabel("aniqlik"); ax.legend(); ax.grid(alpha=.3)
ax.set_title("Chuqurlik oshgani sari overfitting (moons, noise=0.3)")
fig.tight_layout(); fig.savefig(FIG / "chuqurlik_overfitting.png", dpi=130); plt.close(fig)

# 2) Qaror chegaralari: daraxt vs forest -----------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13, 4))
t_shallow = DecisionTree(max_depth=3).fit(Xtr, ytr)
t_deep = DecisionTree().fit(Xtr, ytr)
t0 = time.time()
rf = RandomForest(n_trees=100, random_state=SEED).fit(Xtr, ytr)
res["moons_rf_time_s"] = time.time() - t0
res["moons_rf_test"] = float(np.mean(rf.predict(Xte) == yte))
res["moons_rf_oob"] = rf.oob_score_
boundary(axs[0], t_shallow, Xtr, ytr, f"Daraxt (depth=3) test={np.mean(t_shallow.predict(Xte)==yte):.3f}")
boundary(axs[1], t_deep, Xtr, ytr, f"Daraxt (cheksiz) test={res['moons_depth_none_test']:.3f}")
boundary(axs[2], rf, Xtr, ytr, f"Random forest (100) test={res['moons_rf_test']:.3f}")
fig.tight_layout(); fig.savefig(FIG / "qaror_chegaralari.png", dpi=130); plt.close(fig)

# 3) Daraxtlar soni va OOB -------------------------------------------------
ns = [1, 3, 5, 10, 20, 40, 80]
oobs, tests = [], []
for n in ns:
    m = RandomForest(n_trees=n, random_state=SEED).fit(Xtr, ytr)
    oobs.append(m.oob_score_); tests.append(np.mean(m.predict(Xte) == yte))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ns, oobs, "o-", label="OOB aniqligi"); ax.plot(ns, tests, "s-", label="test aniqligi")
ax.set_xscale("log"); ax.set_xlabel("daraxtlar soni"); ax.set_ylabel("aniqlik"); ax.legend(); ax.grid(alpha=.3)
ax.set_title("OOB bahosi test bahosini taxminan kuzatadi")
fig.tight_layout(); fig.savefig(FIG / "oob_daraxtlar.png", dpi=130); plt.close(fig)
res["oob_curve"] = dict(zip(map(str, ns), map(float, oobs)))

# 4) Breast cancer: noldan vs sklearn --------------------------------------
data = load_breast_cancer()
Xb, yb = data.data, data.target
Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.3, random_state=SEED, stratify=yb)
mine = DecisionTree(max_depth=4).fit(Xtr, ytr)
sk = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(Xtr, ytr)
res["bc_tree_mine"] = float(np.mean(mine.predict(Xte) == yte))
res["bc_tree_sk"] = float(sk.score(Xte, yte))
res["bc_tree_agree"] = float(np.mean(mine.predict(Xte) == sk.predict(Xte)))

t0 = time.time()
rf_m = RandomForest(n_trees=100, random_state=SEED).fit(Xtr, ytr)
res["bc_rf_mine_time_s"] = time.time() - t0
rf_s = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(Xtr, ytr)
res["bc_rf_mine"] = float(np.mean(rf_m.predict(Xte) == yte))
res["bc_rf_sk"] = float(rf_s.score(Xte, yte))
res["bc_rf_mine_oob"] = rf_m.oob_score_
res["bc_rf_sk_oob_refit"] = float(RandomForestClassifier(100, oob_score=True, random_state=SEED).fit(Xtr, ytr).oob_score_)

# 5) Belgilar muhimligi ----------------------------------------------------
k = 10
im, isk = rf_m.importances_, rf_s.feature_importances_
order = np.argsort(im)[::-1][:k]
fig, ax = plt.subplots(figsize=(8, 4.5))
w = 0.4
ax.barh(np.arange(k) - w / 2, im[order], w, label="noldan")
ax.barh(np.arange(k) + w / 2, isk[order], w, label="sklearn")
ax.set_yticks(np.arange(k)); ax.set_yticklabels(data.feature_names[order], fontsize=8)
ax.invert_yaxis(); ax.legend(); ax.set_title("Belgilar muhimligi (impurity kamayishi), top-10")
fig.tight_layout(); fig.savefig(FIG / "belgilar_muhimligi.png", dpi=130); plt.close(fig)
res["top_features"] = list(data.feature_names[order][:5])
res["importance_corr"] = float(np.corrcoef(im, isk)[0, 1])

print(json.dumps(res, indent=2, ensure_ascii=False))
