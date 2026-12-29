"""Tajribalar: Bayes polinomial regressiya, MCMC va analitik posteriorni solishtirish."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bayes import *  # noqa

FIG = Path(__file__).resolve().parents[1] / "figures"
S2, T2, DEG = 0.09, 4.0, 7          # shovqin std=0.3, prior std=2, 5-darajali polinom


def make_data(n, rng, lo=-1.5, hi=1.5):
    x = rng.uniform(lo, hi, n)
    return x, np.sin(2.0 * x) + rng.normal(scale=np.sqrt(S2), size=n)


def main():
    rng = np.random.default_rng(0)
    x, y = make_data(25, rng)
    xt, yt = make_data(400, np.random.default_rng(1), -1.5, 1.5)
    X, Xt = poly_features(x, DEG), poly_features(xt, DEG)

    m, S = posterior_gauss(X, y, S2, T2)
    ridge = Ridge(alpha=S2 / T2, fit_intercept=False).fit(X, y).coef_
    print(f"Posterior o'rtacha vs Ridge: max|farq| = {np.abs(m - ridge).max():.2e}")

    # --- MCMC: 4 zanjir ---
    logp = lambda w: log_posterior(w, X, y, S2, T2)
    def run_chains(adapt):
        out = []
        for c in range(4):
            r = np.random.default_rng(100 + c)
            w0 = r.normal(scale=2.0, size=DEG + 1)        # tarqoq boshlang'ich nuqta
            s, acc, st = metropolis_hastings(logp, w0, 40000, 0.05, r, n_warmup=30000, adapt_cov=adapt)
            out.append(s)
            print(f"[{'adaptiv kov.' if adapt else 'izotrop'}] zanjir {c}: qabul {acc:.3f}, step {st:.4f}")
        return np.array(out)                              # [4, N, d]
    iso = run_chains(False)
    ess_iso = [sum(autocorr_ess(iso[c, :, j]) for c in range(4)) for j in range(DEG + 1)]
    print("izotrop taklif: min ESS =", int(min(ess_iso)), "(160000 dan)")
    chains = run_chains(True)
    allw = chains.reshape(-1, DEG + 1)
    rhat = [gelman_rubin(chains[:, :, j]) for j in range(DEG + 1)]
    ess = [sum(autocorr_ess(chains[c, :, j]) for c in range(4)) for j in range(DEG + 1)]
    print("R-hat:", np.round(rhat, 3), " min ESS:", int(min(ess)))
    mm, ms = allw.mean(0), np.cov(allw.T)
    print(f"MCMC o'rtacha vs analitik: max|farq|/posterior std = {np.abs((mm - m) / np.sqrt(np.diag(S))).max():.3f}, "
          f"std nisbati (MCMC/analitik) = {np.round(np.sqrt(np.diag(ms) / np.diag(S)), 3)}")

    # --- Bashorat va qamrov (coverage) ---
    mean, var = predictive(Xt, m, S, S2)
    z = (yt - mean) / np.sqrt(var)
    cover = np.mean(np.abs(z) < 1.96)
    rmse_bayes = np.sqrt(np.mean((yt - mean) ** 2))
    pw = allw[::20]
    mc_mean = (Xt @ pw.T).mean(1)
    print(f"Test RMSE {rmse_bayes:.4f}; 95% interval qamrovi {cover:.3f}; "
          f"MCMC bashorat o'rtachasi farqi {np.abs(mc_mean - mean).max():.4f}")

    # --- Evidence: polinom darajasini tanlash ---
    degs = list(range(0, 12))
    ev = [log_evidence(poly_features(x, d), y, S2, T2) for d in degs]
    tr = [np.sqrt(np.mean((yt - poly_features(xt, d) @ posterior_gauss(poly_features(x, d), y, S2, T2)[0]) ** 2)) for d in degs]
    print("log-evidence:", np.round(ev, 1), "-> eng yaxshi daraja:", degs[int(np.argmax(ev))])
    print("test RMSE (daraja bo'yicha):", np.round(tr, 3))

    # --- Grafiklar ---
    g = np.linspace(-2.2, 2.2, 200)
    Xg = poly_features(g, DEG)
    gm, gv = predictive(Xg, m, S, S2)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.fill_between(g, gm - 1.96 * np.sqrt(gv), gm + 1.96 * np.sqrt(gv), alpha=0.2, label="95% bashorat oralig'i")
    for w in pw[np.random.default_rng(3).choice(len(pw), 25, replace=False)]:
        ax.plot(g, Xg @ w, color="gray", lw=0.6, alpha=0.6)
    ax.plot(g, gm, "C0", lw=2, label="posterior o'rtacha")
    ax.plot(g, np.sin(2.0 * g), "k--", lw=1, label="haqiqiy sin(2x)")
    ax.scatter(x, y, c="C3", zorder=3, label="o'qitish nuqtalari")
    ax.set_ylim(-2, 2); ax.legend(fontsize=8); ax.set_title("Bayes regressiya: noaniqlik ma'lumotdan uzoqda o'sadi")
    fig.tight_layout(); fig.savefig(FIG / "bashorat.png", dpi=130); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, j in zip(axs, [0, 1, 3]):
        ax.hist(allw[:, j], bins=60, density=True, alpha=0.6, label="MCMC")
        gx = np.linspace(m[j] - 4 * np.sqrt(S[j, j]), m[j] + 4 * np.sqrt(S[j, j]), 200)
        ax.plot(gx, np.exp(-(gx - m[j]) ** 2 / (2 * S[j, j])) / np.sqrt(2 * np.pi * S[j, j]), "r", label="analitik")
        ax.set_title(f"w[{j}] posteriori"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "posterior_gistogramma.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3))
    for c in range(4):
        ax.plot(chains[c, :1500, 1], lw=0.6, label=f"zanjir {c}")
    ax.axhline(m[1], color="k", ls="--"); ax.set_title("Trace: w[1] (tarqoq boshlang'ichdan yaqinlashadi)")
    ax.legend(fontsize=7, ncol=4); fig.tight_layout(); fig.savefig(FIG / "trace.png", dpi=130); plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(6.5, 3.6))
    ax1.plot(degs, ev, "o-", color="C0"); ax1.set_xlabel("polinom darajasi"); ax1.set_ylabel("log-evidence", color="C0")
    ax2 = ax1.twinx(); ax2.plot(degs, tr, "s--", color="C3"); ax2.set_ylabel("test RMSE", color="C3"); ax2.set_ylim(0, 0.8)
    ax1.set_title("Evidence model murakkabligini tanlaydi (test ma'lumotsiz)")
    fig.tight_layout(); fig.savefig(FIG / "evidence.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
