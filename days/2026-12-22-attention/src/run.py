"""Tajribalar: grafiklar va raqamlar. Ishga tushirish: cd src && python run.py"""
import time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from attention import softmax, sdpa_forward, causal_mask
from model import make_data, AttnModel, BagModel, train

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10})
t0 = time.time()

# 1) Formula rasmi (mathtext)
fig = plt.figure(figsize=(7, 1.6)); fig.patch.set_facecolor("white")
fig.text(0.5, 0.62, r"$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\dfrac{QK^{\top}}{\sqrt{d_k}}\right)V$", ha="center", fontsize=18)
fig.text(0.5, 0.15, r"$\mathrm{MHA}(X)=\mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_H)\,W^O,\quad \mathrm{head}_i=\mathrm{Attention}(XW^Q_i,XW^K_i,XW^V_i)$", ha="center", fontsize=11)
fig.savefig(FIG / "formula.png"); plt.close(fig)

# 2) Nega sqrt(dk)? Skalyar ko'paytma dispersiyasi dk ga proporsional
rng = np.random.default_rng(0)
dks = [4, 16, 64, 256]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
std_raw, maxA_raw, maxA_sc = [], [], []
for dk in dks:
    q = rng.normal(size=(2000, 1, dk)); k = rng.normal(size=(2000, 8, dk))
    s = (q * k).sum(-1)
    std_raw.append(s.std())
    maxA_raw.append(softmax(s).max(-1).mean()); maxA_sc.append(softmax(s / np.sqrt(dk)).max(-1).mean())
ax[0].plot(dks, std_raw, "o-", label="haqiqiy std"); ax[0].plot(dks, np.sqrt(dks), "--", label=r"$\sqrt{d_k}$")
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("$d_k$"); ax[0].set_ylabel("q·k ning std"); ax[0].legend(); ax[0].set_title("Ball dispersiyasi $d_k$ bilan o'sadi")
ax[1].plot(dks, maxA_raw, "o-", label="$\\sqrt{d_k}$ ga bo'lmasdan"); ax[1].plot(dks, maxA_sc, "s-", label="bo'lib")
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("$d_k$"); ax[1].set_ylabel("o'rtacha max(A)"); ax[1].legend(); ax[1].set_title("Softmax to'yinishi (8 ta token)")
s = np.array([1.0, 0.5, 0.0, -0.5])
for sc, c in [(1, "C0"), (4, "C1"), (16, "C3")]:
    ax[2].bar(np.arange(4) + 0.27 * [1, 4, 16].index(sc), softmax(s * sc), width=0.27, label=f"ballar × {sc}", color=c)
ax[2].set_title("Katta ballar → deyarli one-hot"); ax[2].legend(); ax[2].set_xlabel("token")
plt.tight_layout(); plt.savefig(FIG / "nega_sqrt_dk.png"); plt.close()
print("score std:", np.round(std_raw, 2), "maxA raw:", np.round(maxA_raw, 3), "scaled:", np.round(maxA_sc, 3))

# 3) Maska misoli
rng = np.random.default_rng(1)
Q = rng.normal(size=(5, 4)); K = rng.normal(size=(5, 4)); V = rng.normal(size=(5, 4))
_, A0, _ = sdpa_forward(Q, K, V); _, A1, _ = sdpa_forward(Q, K, V, causal_mask(5))
fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
for a, M, t in zip(ax, (A0, A1), ("Maskasiz (encoder)", "Causal maska (decoder)")):
    im = a.imshow(M, cmap="Blues", vmin=0, vmax=1); a.set_title(t); a.set_xlabel("kalit pozitsiyasi j"); a.set_ylabel("so'rov pozitsiyasi i")
    for i in range(5):
        for j in range(5): a.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "maska.png"); plt.close()

# 4) Eslab qolish vazifasi: attention vs baseline
P = 6
Xtr, ytr, _ = make_data(20000, P=P, seed=1)
Xte, yte, pos_te = make_data(4000, P=P, seed=2)
res = {}
for name, mk in [("Attention", lambda: AttnModel(32, 2)), ("Bag-of-embeddings", lambda: BagModel(32))]:
    torch.manual_seed(0)
    m = mk(); h = train(m, Xtr, ytr, Xte, yte, epochs=40)
    res[name] = (m, h)
    print(f"{name}: yakuniy loss {h['loss'][-1]:.4f}, test aniqligi {h['test_acc'][-1]:.4f}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for name, (m, h) in res.items():
    ax[0].plot(h["loss"], label=name); ax[1].plot(h["test_acc"], label=name)
ax[0].set_title("O'qitish yo'qotishi"); ax[0].set_xlabel("epoch"); ax[0].set_yscale("log")
ax[1].axhline(1 / 8, color="gray", ls=":", label="tasodifiy (1/8)"); ax[1].set_title("Test aniqligi"); ax[1].set_xlabel("epoch"); ax[1].legend()
ax[0].legend(); plt.tight_layout(); plt.savefig(FIG / "oqitish_egri.png"); plt.close()

# 5) Diqqat xaritalari: so'rov pozitsiyasi (oxirgi) qaysi tokenga qaraydi?
m = res["Attention"][0]
with torch.no_grad():
    sub = (Xte[0][:8], Xte[1][:8]); _, A = m(sub, return_attn=True)
A = A.numpy()                       # (8,H,T,T)
fig, ax = plt.subplots(2, 4, figsize=(12, 5))
for i, a in enumerate(ax.ravel()):
    w = A[i, :, -1, :].mean(0)      # ikkala head o'rtachasi, oxirgi so'rov qatori
    a.bar(range(P + 1), w, color=["C0"] * P + ["C7"]); a.axvline(pos_te[i], color="r", ls="--", lw=1)
    a.set_title(f"misol {i}: to'g'ri pozitsiya={pos_te[i]}", fontsize=9); a.set_ylim(0, 1)
fig.suptitle("So'rov tokeni diqqati (qizil chiziq — kalit joylashgan pozitsiya)")
plt.tight_layout(); plt.savefig(FIG / "diqqat_xaritasi.png"); plt.close()
with torch.no_grad():
    _, At = m(Xte, return_attn=True)
top = At[:, :, -1, :].mean(1).argmax(-1).numpy()
print("diqqat argmax to'g'ri pozitsiyada:", (top == pos_te).mean())
print(f"jami vaqt {time.time()-t0:.1f}s")
