"""Tajribalar: AE vs VAE (2D latent), beta ablyatsiyasi, namuna yaratish. Grafiklar ../figures ga."""
import time, json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from vae import *

FIG = Path(__file__).resolve().parent.parent / "figures"
t0 = time.time()
Xtr, Xte, ytr, yte = load_data(0)
clf = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
print("Tashqi sinfligich test aniqligi:", round(clf.score(Xte, yte), 4))
res = {}

def grid(imgs, n_row, n_col):
    imgs = np.asarray(imgs).reshape(n_row, n_col, 8, 8)
    imgs = np.pad(imgs, ((0, 0), (0, 0), (1, 1), (1, 1)), constant_values=0.0)   # katakchalar orasida oq chegara
    return imgs.transpose(0, 2, 1, 3).reshape(n_row * 10, n_col * 10)

# --- 1. AE vs VAE, 2D latent -----------------------------------------------
ae, ae_hist = train_ae(Xtr, d_z=2)
vae, vh = train_vae(Xtr, d_z=2, beta=1.0)
res["ae2_mse"] = recon_error(ae, Xte, False); res["vae2_mse"] = recon_error(vae, Xte, True)
g = torch.Generator().manual_seed(1)
s_vae = vae.sample(500, g).numpy()
with torch.no_grad():
    zae = ae.enc(torch.tensor(Xtr)); zs = zae.std(0)
    # AE uchun "prior" yo'q; latent kodlarning o'z taqsimotiga mos Gauss (mean/std) dan olamiz,
    # va N(0,1) dan ham — ikkalasini hisobla
    s_ae_std = torch.sigmoid(ae.dec(torch.randn(500, 2, generator=g))).numpy()
    s_ae_fit = torch.sigmoid(ae.dec(zae.mean(0) + torch.randn(500, 2, generator=g) * zs)).numpy()
    mu_tr, _ = vae.encode(torch.tensor(Xtr)); mu_te, lv_te = vae.encode(torch.tensor(Xte))
    zte = ae.enc(torch.tensor(Xte))
res["recog_real"] = recognizability(clf, Xte)
res["recog_vae_prior"] = recognizability(clf, s_vae)
res["recog_ae_N01"] = recognizability(clf, s_ae_std)
res["recog_ae_fitgauss"] = recognizability(clf, s_ae_fit)
for nm, im in [("vae_prior", s_vae), ("ae_N01", s_ae_std), ("ae_fitgauss", s_ae_fit)]:
    res["cov_" + nm] = class_coverage(clf, im)
res["vae2_kl"] = float(vh[-1, 2]); res["vae2_rec"] = float(vh[-1, 1])
res["vae2_latent_std_of_mu"] = [float(v) for v in mu_tr.std(0)]
res["vae2_latent_mean_of_mu"] = [float(v) for v in mu_tr.mean(0)]
res["ae2_latent_range"] = [float(zae.min()), float(zae.max())]
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})

# o'qitish egri chizig'i
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(ae_hist, label="AE: rekonstruksiya (BCE)", color="#d1495b")
ax[0].plot(vh[:, 1], label="VAE: rekonstruksiya", color="#2e86ab")
ax[0].plot(vh[:, 0], label="VAE: -ELBO", color="#2e86ab", ls="--")
ax[0].set_xlabel("epoxa"); ax[0].set_ylabel("yo'qotish (nats / namuna)"); ax[0].legend(); ax[0].set_title("O'qitish egri chiziqlari")
ax[1].plot(vh[:, 2], color="#6a994e"); ax[1].set_xlabel("epoxa"); ax[1].set_ylabel("KL (nats)"); ax[1].set_title("VAE: KL(q(z|x) || N(0,I))")
plt.tight_layout(); plt.savefig(FIG / "oqitish_egri.png", dpi=150); plt.close()

# latent fazo (test)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
for a, Z, t in [(ax[0], zte.numpy(), "AE latent (test)"), (ax[1], mu_te.detach().numpy(), "VAE latent: mu (test)")]:
    sc = a.scatter(Z[:, 0], Z[:, 1], c=yte, cmap="tab10", s=10)
    a.set_title(t); a.set_xlabel("z1"); a.set_ylabel("z2")
ax[1].add_patch(plt.Circle((0, 0), 2, fill=False, ls=":", color="k")); ax[1].set_aspect("equal")
fig.colorbar(sc, ax=ax, label="raqam"); plt.savefig(FIG / "latent_fazo.png", dpi=150, bbox_inches="tight"); plt.close()

# namunalar
fig, ax = plt.subplots(1, 2, figsize=(9, 4.4))
ax[0].imshow(grid(s_vae[:40], 5, 8), cmap="gray_r"); ax[0].set_title("VAE: prior N(0,I) dan namunalar")
ax[1].imshow(grid(s_ae_std[:40], 5, 8), cmap="gray_r"); ax[1].set_title("AE: N(0,I) dan z -> dekoder")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(FIG / "namunalar.png", dpi=150); plt.close()

# rekonstruksiya
with torch.no_grad():
    rv = torch.sigmoid(vae.dec(mu_te[:10])).numpy(); ra = torch.sigmoid(ae(torch.tensor(Xte[:10]))[0]).numpy()
fig, ax = plt.subplots(3, 1, figsize=(8, 3.6))
for a, im, t in zip(ax, [Xte[:10], ra, rv], ["Asl", "AE (2D)", "VAE (2D)"]):
    a.imshow(grid(im, 1, 10), cmap="gray_r"); a.set_ylabel(t, rotation=0, labelpad=30); a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(FIG / "rekonstruksiya.png", dpi=150); plt.close()

# 2D latent bo'ylab "manifold" (VAE dekoderi, z ∈ [-2.5, 2.5]^2)
zs_ = np.linspace(2.5, -2.5, 12); zx = np.linspace(-2.5, 2.5, 12)
Zg = torch.tensor([[a, b] for b in zs_ for a in zx], dtype=torch.float32)
with torch.no_grad(): man = torch.sigmoid(vae.dec(Zg)).numpy()
plt.figure(figsize=(5.5, 5.5)); plt.imshow(grid(man, 12, 12), cmap="gray_r", extent=[-2.5, 2.5, -2.5, 2.5])
plt.xlabel("z1"); plt.ylabel("z2"); plt.title("VAE dekoderi: latent to'r"); plt.tight_layout()
plt.savefig(FIG / "manifold.png", dpi=150); plt.close()

# --- 2. beta ablyatsiyasi (latent 8, 3 seed) ---------------------------------
betas = [0.0, 0.1, 1.0, 4.0]; ab = {}
for b in betas:
    r = []
    for sd in range(3):
        m, h = train_vae(Xtr, d_z=8, beta=b, epochs=100, seed=sd)
        s = m.sample(500, torch.Generator().manual_seed(sd)).numpy()
        r.append([recon_error(m, Xte, True), float(h[-1, 2]), recognizability(clf, s), class_coverage(clf, s)[1]])
    ab[b] = np.mean(r, axis=0).tolist(); print("beta", b, [round(v, 4) for v in ab[b]])
res["beta_ablation"] = {str(k): v for k, v in ab.items()}
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
for j, (t, c) in enumerate([("Test rekonstruksiya MSE", "#2e86ab"), ("KL (nats)", "#6a994e"), ("Prior namunalari: o'rtacha ishonch", "#d1495b"), ("Namunalar sinf entropiyasi (maks 2.30)", "#8338ec")]):
    ax[j].plot(range(len(betas)), [ab[b][j] for b in betas], "o-", color=c)
    ax[j].set_xticks(range(len(betas))); ax[j].set_xticklabels([str(b) for b in betas]); ax[j].set_xlabel("beta"); ax[j].set_title(t, fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "beta_ablyatsiya.png", dpi=150); plt.close()

# formula rasmi
fig = plt.figure(figsize=(7.5, 2.6)); fig.patch.set_facecolor("white")
fig.text(0.02, 0.82, r"$\log p(x)\ \geq\ \mathbb{E}_{q(z|x)}[\log p(x|z)]\ -\ KL(q(z|x)\,\|\,p(z))$  (ELBO)", fontsize=13)
fig.text(0.02, 0.52, r"$KL = -\frac{1}{2}\sum_j\left(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2\right)$", fontsize=13)
fig.text(0.02, 0.22, r"$z=\mu+\sigma\odot\varepsilon,\quad \varepsilon\sim\mathcal{N}(0,I)$  (reparametrizatsiya)", fontsize=13)
plt.savefig(FIG / "formula.png", dpi=150, bbox_inches="tight"); plt.close()

res["vaqt_soniya"] = round(time.time() - t0, 1)
json.dump(res, open(FIG.parent / "natijalar.json", "w"), indent=1)
print("Jami vaqt:", res["vaqt_soniya"], "s")
