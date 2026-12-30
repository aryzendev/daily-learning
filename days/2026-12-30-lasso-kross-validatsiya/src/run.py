"""Tajribalar: sintetik siyrak ma'lumot, Lasso yo'li, CV, Elastic Net, diabetes."""
import time, warnings
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.model_selection import train_test_split
from lasso import (ElasticNetCD, make_alphas, lasso_path, cv_path, select_alpha,
                   standardize_fit, alpha_max)

warnings.filterwarnings("ignore")
FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def make_data(n=150, p=40, k=6, rho=0.5, noise=2.0, seed=0):
    """p ta belgi, o'zaro korrelyatsiya rho; faqat dastlabki k tasi haqiqiy ta'sirga ega."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 1))
    X = np.sqrt(rho) * z + np.sqrt(1 - rho) * rng.normal(size=(n, p))
    w = np.zeros(p)
    w[:k] = np.array([3, -2.5, 2, -1.5, 1.5, 1.0])[:k]
    y = X @ w + 1.0 + noise * rng.normal(size=n)
    return X, y, w


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def main():
    out = {}
    X, y, wt = make_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=0)
    mu, sd = standardize_fit(Xtr)
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd

    # 1) noldan va sklearn solishtirmasi (bitta alpha)
    a0 = 0.15
    t = time.time(); mine = ElasticNetCD(a0).fit(Ztr, ytr); t_m = time.time() - t
    sk = Lasso(alpha=a0, tol=1e-12, max_iter=100000).fit(Ztr, ytr)
    diff = np.abs(mine.coef_ - sk.coef_).max()
    print(f"[1] Lasso alpha={a0}: max|w_noldan - w_sklearn| = {diff:.2e}, nolmas koef: {np.sum(mine.coef_!=0)} vs {np.sum(sk.coef_!=0)}, vaqt {t_m:.3f}s")
    out["diff_lasso"] = diff

    # 2) yo'l va CV
    alphas = make_alphas(Ztr, ytr, n_alphas=60)
    coefs, ints = lasso_path(Ztr, ytr, alphas)
    errs = cv_path(Xtr, ytr, alphas, k=5, seed=1)
    imin, i1 = select_alpha(alphas, errs)
    mean, se = errs.mean(0), errs.std(0, ddof=1) / np.sqrt(5)
    nz = (coefs != 0).sum(1)
    print(f"[2] alpha_max={alphas[0]:.3f}; alpha_min={alphas[imin]:.4f} (nolmas {nz[imin]}), alpha_1SE={alphas[i1]:.4f} (nolmas {nz[i1]})")
    out.update(alpha_min=alphas[imin], alpha_1se=alphas[i1], nz_min=int(nz[imin]), nz_1se=int(nz[i1]))

    # 3) test xatosi: OLS, Lasso(min), Lasso(1SE), Ridge-ga yaqin (l1_ratio=0 CV bilan)
    from numpy.linalg import lstsq
    A = np.c_[Ztr, np.ones(len(ytr))]
    w_ols = lstsq(A, ytr, rcond=None)[0]
    mse_ols = mse(yte, np.c_[Zte, np.ones(len(yte))] @ w_ols)
    res = {"OLS": mse_ols}
    for name, i in [("Lasso alpha_min", imin), ("Lasso 1-SE", i1)]:
        res[name] = mse(yte, Zte @ coefs[i] + ints[i])
    print("[3] test MSE:", {k: round(v, 3) for k, v in res.items()}, "| shovqun dispersiyasi = 4.0")
    out["test"] = res
    sup_true = set(np.where(wt != 0)[0])
    for name, i in [("min", imin), ("1SE", i1)]:
        sup = set(np.where(coefs[i] != 0)[0])
        print(f"    {name}: to'g'ri topilgan {len(sup & sup_true)}/{len(sup_true)}, ortiqcha (soxta) {len(sup - sup_true)}")
        out[f"sup_{name}"] = (len(sup & sup_true), len(sup - sup_true))

    # 4) Elastic Net: korrelyatsiyalangan guruh
    rng = np.random.default_rng(3)
    n = 100
    z = rng.normal(size=(n, 1))
    G = z + 0.05 * rng.normal(size=(n, 5))          # 5 ta deyarli bir xil belgi
    N = rng.normal(size=(n, 10))
    Xg = np.c_[G, N]; yg = G.sum(1) + 0.5 * rng.normal(size=n)
    Zg = (Xg - Xg.mean(0)) / Xg.std(0)
    for lr in (1.0, 0.5):
        m = ElasticNetCD(alpha=0.3, l1_ratio=lr).fit(Zg, yg)
        sk2 = ElasticNet(alpha=0.3, l1_ratio=lr, tol=1e-12, max_iter=100000).fit(Zg, yg)
        print(f"[4] l1_ratio={lr}: guruh koeflari {np.round(m.coef_[:5],2)}; sklearn bilan farq {np.abs(m.coef_-sk2.coef_).max():.1e}")
        out[f"group_{lr}"] = m.coef_[:5].copy()

    # 5) diabetes
    Xd, yd = load_diabetes(return_X_y=True)
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.3, random_state=0)
    mu2, sd2 = standardize_fit(Xd_tr)
    Zd_tr, Zd_te = (Xd_tr - mu2) / sd2, (Xd_te - mu2) / sd2
    al2 = make_alphas(Zd_tr, yd_tr, n_alphas=50)
    e2 = cv_path(Xd_tr, yd_tr, al2, k=5, seed=0)
    j0, j1 = select_alpha(al2, e2)
    c2, i2 = lasso_path(Zd_tr, yd_tr, al2)
    ols = np.linalg.lstsq(np.c_[Zd_tr, np.ones(len(yd_tr))], yd_tr, rcond=None)[0]
    r_ols = mse(yd_te, np.c_[Zd_te, np.ones(len(yd_te))] @ ols)
    r_min = mse(yd_te, Zd_te @ c2[j0] + i2[j0]); r_1 = mse(yd_te, Zd_te @ c2[j1] + i2[j1])
    print(f"[5] diabetes test MSE: OLS {r_ols:.1f}, Lasso min {r_min:.1f} ({(c2[j0]!=0).sum()}/10), Lasso 1SE {r_1:.1f} ({(c2[j1]!=0).sum()}/10)")
    out["diab"] = (r_ols, r_min, r_1, int((c2[j0]!=0).sum()), int((c2[j1]!=0).sum()))

    # --- grafiklar ---
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for j in range(coefs.shape[1]):
        ax[0].plot(np.log10(alphas), coefs[:, j], color="C3" if wt[j] != 0 else "0.6", lw=1.6 if wt[j] != 0 else 0.8)
    ax[0].set(xlabel="log10(alpha)", ylabel="koeffitsient", title="Lasso yo'li (qizil = haqiqiy belgilar)")
    ax[0].invert_xaxis()
    ax[1].plot(np.log10(alphas), nz, color="C0"); ax[1].invert_xaxis()
    ax[1].set(xlabel="log10(alpha)", ylabel="nolmas koeffitsientlar soni", title="Siyraklik alpha'ga qarab")
    fig.tight_layout(); fig.savefig(FIG / "lasso_yoli.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.errorbar(np.log10(alphas), mean, yerr=se, fmt="o-", ms=3, color="C0", ecolor="0.7")
    ax.axvline(np.log10(alphas[imin]), color="C3", ls="--", label=f"alpha_min ({nz[imin]} belgi)")
    ax.axvline(np.log10(alphas[i1]), color="C2", ls="--", label=f"1-SE ({nz[i1]} belgi)")
    ax.invert_xaxis(); ax.set(xlabel="log10(alpha)", ylabel="5-fold CV MSE", title="Kross-validatsiya egri chizig'i"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "cv_egri.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(wt)); wd = 0.27
    ax.bar(x - wd, wt, wd, label="haqiqiy", color="0.4")
    ax.bar(x, coefs[imin] / sd, wd, label="Lasso alpha_min", color="C0")
    ax.bar(x + wd, w_ols[:-1] / sd, wd, label="OLS", color="C1", alpha=0.7)
    ax.set(xlabel="belgi indeksi", ylabel="koeffitsient (asl shkalada)", title="Koeffitsientlarni tiklash"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "koeffitsientlar.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for a, lr in zip(ax, (1.0, 0.5)):
        a.bar(range(15), ElasticNetCD(0.3, lr).fit(Zg, yg).coef_,
              color=["C3"]*5 + ["0.6"]*10)
        a.set(title=f"l1_ratio={lr} ({'Lasso' if lr==1 else 'Elastic Net'})", xlabel="belgi (0-4: korrelyatsiyalangan guruh)")
    ax[0].set_ylabel("koeffitsient")
    fig.tight_layout(); fig.savefig(FIG / "elastic_net_guruh.png", dpi=130); plt.close(fig)
    return out


if __name__ == "__main__":
    main()
