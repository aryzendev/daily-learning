"""Tajribalar va grafiklar. Ishga tushirish: cd src && python run.py"""
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine, load_digits, make_moons
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from knn import KNNClassifier, KDTree, pairwise_dist

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
SEED = 0


def cv_acc(make, X, y, folds=5, scale=True):
    accs = []
    for tr, va in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(X, y):
        Xtr, Xva = X[tr], X[va]
        if scale:  # shkala faqat train'dan o'rganiladi (sizish yo'q)
            sc = StandardScaler().fit(Xtr); Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
        accs.append(make().fit(Xtr, y[tr]).score(Xva, y[va]))
    return float(np.mean(accs))


# 1) Wine: k tanlash (CV) va sklearn bilan solishtirish, shkalaning ta'siri
X, y = load_wine(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
ks = list(range(1, 41))
cv_s = [cv_acc(lambda: KNNClassifier(k), Xtr, ytr) for k in ks]
cv_raw = [cv_acc(lambda: KNNClassifier(k), Xtr, ytr, scale=False) for k in ks]
best_k = ks[int(np.argmax(cv_s))]
sc = StandardScaler().fit(Xtr)
mine = KNNClassifier(best_k).fit(sc.transform(Xtr), ytr)
sk = KNeighborsClassifier(best_k).fit(sc.transform(Xtr), ytr)
te_mine, te_sk = mine.score(sc.transform(Xte), yte), sk.score(sc.transform(Xte), yte)
te_raw = KNNClassifier(best_k).fit(Xtr, ytr).score(Xte, yte)
print(f"[wine] eng yaxshi k={best_k} CV(shkalali)={max(cv_s):.3f} CV(shkalasiz, eng yaxshi)={max(cv_raw):.3f}")
print(f"[wine] test: noldan={te_mine:.3f} sklearn={te_sk:.3f} shkalasiz={te_raw:.3f}")
plt.figure(figsize=(6, 4))
plt.plot(ks, cv_s, label="standartlashtirilgan"); plt.plot(ks, cv_raw, label="xom (shkalasiz)")
plt.axvline(best_k, ls="--", c="gray"); plt.xlabel("k"); plt.ylabel("5-fold CV aniqligi")
plt.title("Wine: k tanlash va shkalaning ta'siri"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(FIG / "wine_k_shkala.png", dpi=130); plt.close()

# 2) Qaror chegarasi: k=1, 15, 100 (moons)
Xm, ym = make_moons(300, noise=0.35, random_state=SEED)
Xmtr, Xmte, ymtr, ymte = train_test_split(Xm, ym, test_size=0.4, random_state=SEED)
gx, gy = np.meshgrid(np.linspace(-2, 3, 200), np.linspace(-1.5, 2, 200))
G = np.c_[gx.ravel(), gy.ravel()]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
for a, k in zip(ax, (1, 15, 100)):
    m = KNNClassifier(k).fit(Xmtr, ymtr)
    a.contourf(gx, gy, m.predict(G).reshape(gx.shape), alpha=.25, cmap="coolwarm")
    a.scatter(*Xmtr.T, c=ymtr, cmap="coolwarm", s=12, edgecolor="k", lw=.3)
    a.set_title(f"k={k}: train {m.score(Xmtr, ymtr):.2f}, test {m.score(Xmte, ymte):.2f}")
    print(f"[moons] k={k} train={m.score(Xmtr, ymtr):.3f} test={m.score(Xmte, ymte):.3f}")
plt.tight_layout(); plt.savefig(FIG / "qaror_chegarasi.png", dpi=130); plt.close()

# 3) O'lchov la'nati: shovqinli feature'lar qo'shamiz
rng = np.random.default_rng(SEED)
Xb, yb = make_moons(600, noise=0.25, random_state=SEED)
dims, accs, contrast = [2, 5, 10, 20, 50, 100, 200], [], []
for d in dims:
    Xd = np.c_[Xb, rng.normal(size=(len(Xb), d - 2))] if d > 2 else Xb
    accs.append(cv_acc(lambda: KNNClassifier(5), Xd, yb))
    D = pairwise_dist(Xd[:200], Xd[200:400])
    contrast.append(float(((D.max(1) - D.min(1)) / D.min(1)).mean()))
    print(f"[la'nat] d={d:3d} CV acc={accs[-1]:.3f} nisbiy kontrast={contrast[-1]:.2f}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(dims, accs, "o-"); ax[0].set_xscale("log"); ax[0].set_xlabel("o'lchov d (2 ta foydali + d-2 shovqin)")
ax[0].set_ylabel("5-NN CV aniqligi"); ax[0].grid(alpha=.3)
ax[1].plot(dims, contrast, "o-", c="C1"); ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_xlabel("o'lchov d"); ax[1].set_ylabel("(maks-min)/min masofa"); ax[1].grid(alpha=.3)
plt.suptitle("O'lchov la'nati"); plt.tight_layout(); plt.savefig(FIG / "olchov_lanati.png", dpi=130); plt.close()

# 4) KD-daraxt: masofa hisoblari va tezlik o'lchov bo'yicha
N, Q, K = 5000, 50, 5
rows = []
for d in (2, 3, 5, 8, 12, 20):
    Xs = np.random.default_rng(1).normal(size=(N, d)); Qs = np.random.default_rng(2).normal(size=(Q, d))
    t = KDTree(Xs, 16)
    t0 = time.perf_counter(); [t.query(q, K) for q in Qs]; t_kd = time.perf_counter() - t0
    frac = t.n_dist / Q / N
    rows.append((d, frac)); print(f"[kd] d={d:2d} ko'rilgan ulush={frac:.3f} vaqt={t_kd:.2f}s")
plt.figure(figsize=(5.5, 3.8)); plt.plot(*zip(*rows), "o-"); plt.axhline(1, ls="--", c="gray")
plt.xlabel("o'lchov d"); plt.ylabel("hisoblangan masofalar ulushi (brute=1)")
plt.title("KD-daraxt samaradorligi d ortishi bilan yo'qoladi"); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(FIG / "kdtree_ulush.png", dpi=130); plt.close()

# 5) digits: vaznli ovoz va metrikalar
Xd, yd = load_digits(return_X_y=True)
Xdtr, Xdte, ydtr, ydte = train_test_split(Xd, yd, test_size=0.3, random_state=SEED, stratify=yd)
for met in ("euclidean", "manhattan", "cosine"):
    for w in ("uniform", "distance"):
        s = KNNClassifier(3, met, w).fit(Xdtr, ydtr).score(Xdte, ydte)
        print(f"[digits] {met:9s} {w:8s} test={s:.4f}")
print(f"[digits] sklearn k=3 euclid: {KNeighborsClassifier(3).fit(Xdtr, ydtr).score(Xdte, ydte):.4f}")
