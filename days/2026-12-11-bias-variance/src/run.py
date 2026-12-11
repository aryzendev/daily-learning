"""Tajribalarni ishga tushirib, grafiklarni figures/ ga saqlaydi."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

from bias_variance import (tajriba, namuna_ol, haqiqiy_funksiya, ridge_fit,
                           vandermonde, bashorat)

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG, exist_ok=True)
DARAJALAR = list(range(1, 13))


def spagetti():
    """Har xil murakkablikdagi modellarning 40 ta o'qitilgan nusxasi."""
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for a, d in zip(ax, [1, 4, 12]):
        r = tajriba(d, R=300, seed=1)
        for p in r["P"][:40]:
            a.plot(r["x_test"], p, color="tab:blue", alpha=0.15, lw=1)
        a.plot(r["x_test"], r["P"].mean(0), color="tab:red", lw=2, label="o'rtacha bashorat")
        a.plot(r["x_test"], haqiqiy_funksiya(r["x_test"]), "k--", lw=2, label="haqiqiy f(x)")
        a.set_title(f"daraja={d}\nbias²={r['bias2']:.3f}, var={r['variance']:.3f}")
        a.set_ylim(-2, 2); a.set_xlabel("x")
    ax[0].legend(loc="lower left", fontsize=8)
    plt.tight_layout(); plt.savefig(f"{FIG}/spagetti.png", dpi=130); plt.close()


def daraja_egri():
    res = [tajriba(d, R=300, seed=2) for d in DARAJALAR]
    plt.figure(figsize=(7, 4.2))
    plt.plot(DARAJALAR, [r["bias2"] for r in res], "o-", label="bias²")
    plt.plot(DARAJALAR, [r["variance"] for r in res], "s-", label="variance")
    plt.plot(DARAJALAR, [r["test_mse"] for r in res], "^-k", label="test MSE")
    plt.axhline(0.3**2, color="gray", ls=":", label="shovqin σ²")
    plt.yscale("log"); plt.xlabel("polinom darajasi"); plt.ylabel("xato (log shkala)")
    plt.title("Bias-variance kelishuvi (trade-off)"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{FIG}/daraja_egri.png", dpi=130); plt.close()
    return res


def lambda_egri():
    lams = np.logspace(-6, 1, 15)
    res = [tajriba(12, lam=l, R=300, seed=3) for l in lams]
    plt.figure(figsize=(7, 4.2))
    plt.semilogx(lams, [r["bias2"] for r in res], "o-", label="bias²")
    plt.semilogx(lams, [r["variance"] for r in res], "s-", label="variance")
    plt.semilogx(lams, [r["test_mse"] for r in res], "^-k", label="test MSE")
    plt.xlabel("λ (L2 regulyarizatsiya)"); plt.ylabel("xato"); plt.ylim(0, 0.5)
    plt.title("Daraja=12 da Ridge: λ variance'ni kamaytiradi"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{FIG}/lambda_egri.png", dpi=130); plt.close()
    return lams, res


def sklearn_solishtirma():
    rng = np.random.default_rng(5)
    x, y = namuna_ol(25, rng)
    xt = np.linspace(0, 1, 200)
    w = ridge_fit(vandermonde(x, 6), y, 0.01)
    mine = bashorat(w, xt, 6)
    m = Ridge(alpha=0.01).fit(vandermonde(x, 6)[:, 1:], y)  # P_0 ustuni = intercept
    ref = m.predict(vandermonde(xt, 6)[:, 1:])
    return np.abs(mine - ref).max()


if __name__ == "__main__":
    spagetti()
    res = daraja_egri()
    print("daraja | bias^2 | variance | bias2+var+sigma2 | test MSE")
    for d, r in zip(DARAJALAR, res):
        print(f"{d:6d} | {r['bias2']:.4f} | {r['variance']:.4f} | {r['yigindi']:.4f} | {r['test_mse']:.4f}")
    eng = min(zip(DARAJALAR, res), key=lambda t: t[1]["test_mse"])
    print("Eng yaxshi daraja:", eng[0], "test MSE =", round(eng[1]["test_mse"], 4))
    lams, lr = lambda_egri()
    i = int(np.argmin([r["test_mse"] for r in lr]))
    print(f"Daraja=12: lam=1e-6 test MSE={lr[0]['test_mse']:.4f}; eng yaxshi lam={lams[i]:.2e} test MSE={lr[i]['test_mse']:.4f}")
    print("noldan vs sklearn Ridge, max |farq| =", sklearn_solishtirma())
