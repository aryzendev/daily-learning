"""Tajribalar: raqamlar va grafiklar. Ishga tushirish: python src/run.py"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA as SkPCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from svd_pca import PCA, low_rank, power_iteration_svd, svd_eigh

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
t0 = time.time()
X, y = load_digits(return_X_y=True)
X = X.astype(float)
print("Ma'lumot:", X.shape)

# 1. SVD: noldan vs numpy
U, S, Vt = svd_eigh(X)
S_np = np.linalg.svd(X, compute_uv=False)
print("SVD qayta tiklash xatosi:", np.abs((U * S) @ Vt - X).max())
print("Singulyar qiymatlar farqi (max):", np.abs(S[:len(S_np)] - S_np[:len(S)]).max())
Up, Sp, Vtp = power_iteration_svd(X, 5)
print("Power iteration top-5 S:", np.round(Sp, 3), "| numpy:", np.round(S_np[:5], 3))

# 2. Eckart–Young: xato = sqrt(qolgan S^2 yig'indisi)
ks = [1, 2, 5, 10, 20, 30, 40, 50]
errs = [np.linalg.norm(X - low_rank(U, S, Vt, k)) for k in ks]
theory = [np.sqrt((S[k:] ** 2).sum()) for k in ks]
for k, e, t in zip(ks, errs, theory):
    print(f"rank {k:2d}: Frobenius xato {e:9.3f} | nazariy {t:9.3f}")

# 3. PCA: noldan vs sklearn
pca = PCA(2).fit(X)
sk = SkPCA(2, svd_solver="full").fit(X)
print("PCA dispersiya nisbati:", np.round(pca.explained_variance_ratio_, 4),
      "| sklearn:", np.round(sk.explained_variance_ratio_, 4))
print("Komponentlar farqi (max):", np.abs(np.abs(pca.components_) - np.abs(sk.components_)).max())

# 4. Klassifikatsiya: PCA bilan o'lchamni kamaytirish (leakage'siz: PCA faqat train'da fit)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
base = LogisticRegression(max_iter=2000).fit(Xtr, ytr).score(Xte, yte)
print(f"Asl 64 o'lcham: test aniqligi {base:.4f}")
accs = {}
for k in [2, 5, 10, 20, 30]:
    p = PCA(k).fit(Xtr)
    m = LogisticRegression(max_iter=2000).fit(p.transform(Xtr), ytr)
    accs[k] = m.score(p.transform(Xte), yte)
    print(f"PCA k={k:2d}: test aniqligi {accs[k]:.4f}")

# --- Grafiklar ---
full = PCA(64).fit(X)
cum = np.cumsum(full.all_variance_) / full.all_variance_.sum()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(range(1, 21), full.all_variance_[:20] / full.all_variance_.sum())
ax[0].set(title="Scree grafigi: har komponent dispersiyasi", xlabel="komponent", ylabel="nisbat")
ax[1].plot(range(1, 65), cum, "o-", ms=3)
ax[1].axhline(0.95, color="r", ls="--"); ax[1].set(title="Yig'indi dispersiya", xlabel="komponent soni")
k95 = int(np.argmax(cum >= 0.95)) + 1
print("95% dispersiya uchun komponentlar:", k95)
plt.tight_layout(); plt.savefig(FIG / "scree.png", dpi=130); plt.close()

Z = pca.transform(X)
plt.figure(figsize=(6, 5))
sc = plt.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=8)
plt.colorbar(sc); plt.title("Raqamlar: 2 ta PCA komponent"); plt.xlabel("PC1"); plt.ylabel("PC2")
plt.tight_layout(); plt.savefig(FIG / "pca_2d.png", dpi=130); plt.close()

fig, ax = plt.subplots(2, 6, figsize=(11, 4))
idx = 0
for j, k in enumerate([1, 2, 5, 10, 20, 64]):
    rec = low_rank(U, S, Vt, min(k, len(S)))[idx].reshape(8, 8)
    ax[0, j].imshow(rec, cmap="gray_r"); ax[0, j].set_title(f"rank {k}"); ax[0, j].axis("off")
    rec2 = low_rank(U, S, Vt, min(k, len(S)))[5].reshape(8, 8)
    ax[1, j].imshow(rec2, cmap="gray_r"); ax[1, j].axis("off")
plt.suptitle("Rank-k yaqinlashuv: rank oshgan sari rasm aniqlashadi")
plt.tight_layout(); plt.savefig(FIG / "low_rank.png", dpi=130); plt.close()

plt.figure(figsize=(6, 4))
plt.semilogy(ks, errs, "o-", label="haqiqiy xato")
plt.semilogy(ks, theory, "x--", label="Eckart–Young: sqrt(Σ qolgan σ²)")
plt.xlabel("rank k"); plt.ylabel("Frobenius xato"); plt.legend(); plt.title("Eckart–Young teoremasi")
plt.tight_layout(); plt.savefig(FIG / "eckart_young.png", dpi=130); plt.close()

plt.figure(figsize=(6, 4))
plt.plot(list(accs), list(accs.values()), "o-", label="PCA + LogReg")
plt.axhline(base, color="r", ls="--", label="64 o'lcham")
plt.xlabel("komponentlar soni"); plt.ylabel("test aniqligi"); plt.legend(); plt.title("PCA va aniqlik")
plt.tight_layout(); plt.savefig(FIG / "pca_accuracy.png", dpi=130); plt.close()
print(f"Jami vaqt: {time.time()-t0:.1f}s")
