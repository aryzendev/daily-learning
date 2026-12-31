"""Tajribalar: pozitsion kodlash ablyatsiyasi, generalizatsiya, attention xaritalari, grafiklar."""
import json, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from transformer import (train, evaluate, make_batch, sinusoidal_pe, MiniTransformer, SEP)

torch.set_num_threads(4)
FIG = Path(__file__).resolve().parent.parent / "figures"
OUT = Path(__file__).resolve().parent.parent / "natijalar.json"
L = 8
res = {}
t0 = time.time()

# 1) pozitsion kodlash ablyatsiyasi (3 seed)
models, hists = {}, {}
for pos in ["sin", "learned", "none"]:
    accs, toks = [], []
    for seed in range(3):
        m, h = train(pos=pos, L=L, seed=seed, steps=1500)
        em, ta = evaluate(m, L)
        accs.append(em); toks.append(ta)
        if seed == 0:
            models[pos], hists[pos] = m, h
        print(f"{pos} seed={seed}: exact={em:.3f} token={ta:.3f}  t={time.time()-t0:.0f}s", flush=True)
    res[pos] = {"exact": accs, "token": toks, "exact_mean": float(np.mean(accs)), "token_mean": float(np.mean(toks)),
                "final_loss_seed0": hists[pos][-1][1]}

# 2) o'qitishdagi uzunlikdan boshqa uzunlikda sinash (generalizatsiya)
gen_res = {}
for pos in ["sin", "learned"]:
    gen_res[pos] = {}
    m = models[pos]
    # model max_len = 2L+1 uchun qurilgan: L=8 dan kichik uzunliklarni sinaymiz (bashorat sinfi bir xil)
    for l in [4, 6, 8]:
        try:
            em, ta = evaluate(m, l)
        except Exception as e:
            em, ta = float("nan"), float("nan")
        gen_res[pos][l] = {"exact": em, "token": ta}
res["uzunlik_generalizatsiya"] = {p: {str(k): v for k, v in d.items()} for p, d in gen_res.items()}
print("generalizatsiya:", res["uzunlik_generalizatsiya"])

# grafik: o'qitish egri chizig'i
plt.figure(figsize=(6, 3.8))
for pos, lab in [("sin", "sinusli"), ("learned", "o'rganiladigan"), ("none", "pozitsiyasiz")]:
    s, l = zip(*hists[pos]); plt.plot(s, l, label=lab)
plt.axhline(np.log(10), ls=":", c="gray"); plt.text(900, np.log(10) + 0.05, "tasodifiy taxmin ln10", color="gray", fontsize=8)
plt.xlabel("qadam"); plt.ylabel("yo'qotish (javob qismi)"); plt.title("Pozitsion kodlash ablyatsiyasi (seed 0)")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(FIG / "oqitish_egri.png", dpi=150); plt.close()

# grafik: aniqlik bar
plt.figure(figsize=(5.5, 3.6))
names = ["sin", "learned", "none"]; labs = ["sinusli", "o'rganiladigan", "pozitsiyasiz"]
for i, p in enumerate(names):
    plt.bar(i - 0.2, res[p]["exact_mean"], 0.4, color="#1a4a7a", label="to'liq mos" if i == 0 else None)
    plt.bar(i + 0.2, res[p]["token_mean"], 0.4, color="#7aa6d1", label="token aniqligi" if i == 0 else None)
    plt.scatter([i - 0.2] * 3, res[p]["exact"], c="k", s=8, zorder=3)
plt.xticks(range(3), labs); plt.ylim(0, 1.05); plt.ylabel("aniqlik (3 seed o'rtachasi)")
plt.legend(); plt.title("Teskari aylantirish, L=8"); plt.tight_layout(); plt.savefig(FIG / "aniqlik.png", dpi=150); plt.close()

# grafik: pozitsion kodlash matritsasi
plt.figure(figsize=(5, 3.5)); plt.imshow(sinusoidal_pe(17, 64).numpy().T, aspect="auto", cmap="RdBu")
plt.xlabel("pozitsiya"); plt.ylabel("o'lcham"); plt.colorbar(); plt.title("Sinusli pozitsion kodlash")
plt.tight_layout(); plt.savefig(FIG / "pozitsion_kodlash.png", dpi=150); plt.close()

# grafik: attention xaritalari (sin modeli, bitta namuna)
m = models["sin"]; m.eval()
g = torch.Generator().manual_seed(7)
tok = make_batch(1, L, g)
with torch.no_grad():
    m(tok[:, :-1])
fig, ax = plt.subplots(2, 4, figsize=(12, 6))
labels = [str(t) if t != SEP else "|" for t in tok[0, :-1].tolist()]
for li in range(2):
    w = m.blocks[li].att.last_w[0]
    for hi in range(4):
        ax[li, hi].imshow(w[hi].numpy(), cmap="viridis", vmin=0, vmax=1)
        ax[li, hi].set_title(f"qatlam {li+1}, bosh {hi+1}", fontsize=9)
        ax[li, hi].set_xticks(range(len(labels))); ax[li, hi].set_xticklabels(labels, fontsize=6)
        ax[li, hi].set_yticks(range(len(labels))); ax[li, hi].set_yticklabels(labels, fontsize=6)
fig.suptitle("Attention vaznlari (satr = so'rovchi pozitsiya, ustun = e'tibor qaratiladigan pozitsiya)")
plt.tight_layout(); plt.savefig(FIG / "attention_xaritalari.png", dpi=150); plt.close()

# kvantitativ: javob pozitsiyalarida eng kuchli "antidiagonal" e'tibor ulushi
with torch.no_grad():
    gb = torch.Generator().manual_seed(99); tb = make_batch(500, L, gb); m(tb[:, :-1])
anti = []
for li in range(2):
    w = m.blocks[li].att.last_w  # (B,h,T,T)
    best = 0
    for hi in range(4):
        # javobning j-tokenini (j=0..L-1) bashorat qiluvchi pozitsiya: L+j; kerakli manba x_{L-1-j} pozitsiyasi L-1-j
        s = np.mean([w[:, hi, L + j, L - 1 - j].mean().item() for j in range(L)])
        best = max(best, s)
    anti.append(best)
res["antidiagonal_eng_yaxshi_bosh"] = anti
print("antidiagonal e'tibor (qatlam1, qatlam2):", anti)

# formulalar
fig = plt.figure(figsize=(7, 2.6)); fig.patch.set_facecolor("white")
fig.text(0.02, 0.78, r"$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}+M\right)V$", fontsize=14)
fig.text(0.02, 0.42, r"$M_{ij}=0\ (j\leq i),\quad M_{ij}=-\infty\ (j>i)$   (sababiy niqob)", fontsize=12)
fig.text(0.02, 0.08, r"$PE_{(p,2i)}=\sin\!\left(\frac{p}{10000^{2i/d}}\right),\ PE_{(p,2i+1)}=\cos\!\left(\frac{p}{10000^{2i/d}}\right)$", fontsize=12)
plt.savefig(FIG / "formula.png", dpi=170, bbox_inches="tight"); plt.close()

res["jami_vaqt_s"] = time.time() - t0
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
print("jami", res["jami_vaqt_s"])
