"""Tajribalar: moslik, k-means++ vs tasodifiy, tirsak va silhouette, k-means'ning cheklovi (oy shakli)."""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans as SK
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score

from kmeans import KMeans, silhouette

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
t0 = time.time()

X, y = make_blobs(600, centers=4, cluster_std=[0.8, 1.0, 0.6, 1.2], random_state=7)

# 1) Noldan vs sklearn
mine = KMeans(4, n_init=10, seed=0).fit(X)
sk = SK(n_clusters=4, n_init=10, random_state=0).fit(X)
print(f"inertia: noldan={mine.inertia_:.3f} sklearn={sk.inertia_:.3f}")
print(f"ARI(noldan, sklearn)={adjusted_rand_score(mine.labels_, sk.labels_):.4f}  ARI(noldan, haqiqiy)={adjusted_rand_score(y, mine.labels_):.4f}")
print(f"silhouette: noldan={silhouette(X, mine.labels_):.4f} sklearn={silhouette_score(X, mine.labels_):.4f}")

# 2) k-means++ vs tasodifiy boshlanish (n_init=1, 100 urinish)
res = {}
for init in ("random", "kmeans++"):
    res[init] = np.array([KMeans(4, init=init, n_init=1, seed=s).fit(X).inertia_ for s in range(100)])
    print(f"{init:9s} n_init=1: o'rtacha inertia={res[init].mean():.1f}, eng yomoni={res[init].max():.1f}")
best = min(res["random"].min(), res["kmeans++"].min())
for init in res:
    print(f"  {init}: yaxshi yechim (<1.01*min) ulushi = {np.mean(res[init] < 1.01 * best):.2f}")

# 3) Tirsak va silhouette
ks = range(2, 10)
inert = [KMeans(k, seed=0).fit(X).inertia_ for k in ks]
sil = [silhouette(X, KMeans(k, seed=0).fit(X).labels_) for k in ks]
print("k bo'yicha silhouette:", {k: round(float(s), 3) for k, s in zip(ks, sil)})
print("eng yaxshi k (silhouette):", list(ks)[int(np.argmax(sil))])

# 4) Cheklov: oy shakli
Xm, ym = make_moons(400, noise=0.06, random_state=0)
mm = KMeans(2, seed=0).fit(Xm)
ari_moons = adjusted_rand_score(ym, mm.labels_)
print(f"oy shakli: ARI={ari_moons:.3f} (1 = mukammal)")

# Grafiklar
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(*X.T, c=mine.labels_, s=10, cmap="tab10")
ax[0].scatter(*mine.centers_.T, c="k", marker="X", s=150, edgecolor="w")
ax[0].set_title("k-means natijasi (X — markazlar)")
ax[1].plot(mine.history_, "o-")
ax[1].set(title="Bitta urinishda inertia kamayishi", xlabel="iteratsiya", ylabel="inertia")
plt.tight_layout(); plt.savefig(FIG / "klasterlar.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(list(ks), inert, "o-"); ax[0].set(title="Tirsak usuli", xlabel="k", ylabel="inertia")
ax[1].plot(list(ks), sil, "o-", c="C1"); ax[1].set(title="Silhouette", xlabel="k", ylabel="o'rtacha silhouette")
plt.tight_layout(); plt.savefig(FIG / "tirsak_silhouette.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist([res["random"], res["kmeans++"]], bins=15, label=["tasodifiy", "k-means++"])
ax.set(title="100 ta bitta-urinish: yakuniy inertia", xlabel="inertia", ylabel="soni"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "init_solishtirish.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(*Xm.T, c=ym, s=10); ax[0].set_title("Haqiqiy guruhlar")
ax[1].scatter(*Xm.T, c=mm.labels_, s=10); ax[1].scatter(*mm.centers_.T, c="k", marker="X", s=150, edgecolor="w")
ax[1].set_title(f"k-means (ARI={ari_moons:.2f}) — to'g'ri chiziq bilan bo'ladi")
plt.tight_layout(); plt.savefig(FIG / "oy_shakli.png", dpi=130); plt.close()
print(f"jami vaqt: {time.time()-t0:.1f} s")
