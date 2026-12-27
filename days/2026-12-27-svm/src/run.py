"""Tajribalar va grafiklar. Ishga tushirish: cd src && python run.py"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits, make_blobs, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC as SkSVC

from svm import SVC, fit_primal_linear, primal_objective

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25})


def grid_for(X, n=250):
    x0, x1 = X[:, 0].min() - .6, X[:, 0].max() + .6
    y0, y1 = X[:, 1].min() - .6, X[:, 1].max() + .6
    xx, yy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def plot_boundary(ax, m, X, y, title):
    xx, yy, P = grid_for(X)
    Z = m.decision_function(P).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-99, 0, 99], colors=["#fde0dd", "#deebf7"], alpha=.8)
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"], linewidths=1)
    ax.scatter(X[:, 0], X[:, 1], c=np.where(y == 1, "#2171b5", "#cb181d"), s=14, edgecolor="w", linewidth=.3)
    ax.scatter(m.sv_X_[:, 0], m.sv_X_[:, 1], s=60, facecolor="none", edgecolor="k", linewidth=.8)
    ax.set_title(title, fontsize=9)


def main():
    out = {}
    # 1) chiziqli: SMO vs sklearn vs primal subgradient
    X, y = make_blobs(200, centers=[[-1.2, -1], [1.2, 1]], cluster_std=1.1, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, random_state=0, stratify=y)
    t = time.time(); mine = SVC(C=1.0, kernel="linear").fit(Xtr, ytr); tm = time.time() - t
    sk = SkSVC(C=1.0, kernel="linear", tol=1e-4).fit(Xtr, ytr)
    w_sk, b_sk = sk.coef_.ravel(), float(sk.intercept_[0])
    w_p, b_p, hist, cl = fit_primal_linear(Xtr, ytr, C=1.0, epochs=4000)
    ysig = np.where(ytr == 1, 1., -1.)
    p_dual = primal_objective(mine.coef_, mine.b_, Xtr, ysig, 1.0)
    p_sub = primal_objective(w_p, b_p, Xtr, ysig, 1.0)
    out["lin"] = dict(w_mine=mine.coef_, b_mine=mine.b_, w_sk=w_sk, b_sk=b_sk, w_p=w_p, b_p=b_p,
                      acc_mine=mine.score(Xte, yte), acc_sk=sk.score(Xte, yte),
                      nsv_mine=len(mine.support_), nsv_sk=len(sk.support_), p_dual=p_dual, p_sub=p_sub,
                      dual_obj=mine.dual_obj_, iters=mine.n_iter_, sec=tm)
    print("CHIZIQLI", out["lin"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    plot_boundary(ax[0], mine, Xtr, ytr, f"SMO (noldan): tayanch vektor={len(mine.support_)}, test acc={out['lin']['acc_mine']:.3f}")
    ax[1].plot(hist, color="#2171b5", label="subgradient (primal)")
    ax[1].axhline(p_dual, color="#cb181d", ls="--", label=f"SMO yechimi primal qiymati = {p_dual:.3f}")
    ax[1].set_yscale("log"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("primal maqsad"); ax[1].legend(); ax[1].set_title("Primal va dual bir optimumga keladi", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "chiziqli_primal_dual.png"); plt.close(fig)

    # 2) RBF moons
    X, y = make_moons(300, noise=.25, random_state=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, random_state=0, stratify=y)
    mine = SVC(C=1.0, kernel="rbf", gamma=1.0).fit(Xtr, ytr)
    sk = SkSVC(C=1.0, kernel="rbf", gamma=1.0, tol=1e-4).fit(Xtr, ytr)
    d_m, d_s = mine.decision_function(Xte), sk.decision_function(Xte)
    out["moons"] = dict(acc_mine=mine.score(Xte, yte), acc_sk=sk.score(Xte, yte),
                        agree=float((mine.predict(Xte) == sk.predict(Xte)).mean()),
                        max_dec_diff=float(np.abs(d_m - d_s).max()),
                        nsv_mine=len(mine.support_), nsv_sk=len(sk.support_), iters=mine.n_iter_)
    print("MOONS", out["moons"])

    # 3) C va gamma ta'siri
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    rows = []
    for ax, (C, g) in zip(axes.ravel(), [(0.1, 1), (1, 1), (100, 1), (1, 0.1), (1, 10), (100, 50)]):
        m = SVC(C=C, kernel="rbf", gamma=g).fit(Xtr, ytr)
        tr, te = m.score(Xtr, ytr), m.score(Xte, yte)
        rows.append((C, g, tr, te, len(m.support_)))
        plot_boundary(ax, m, Xtr, ytr, f"C={C}, gamma={g}\ntrain={tr:.2f} test={te:.2f} SV={len(m.support_)}")
    fig.tight_layout(); fig.savefig(FIG / "C_gamma_tasiri.png"); plt.close(fig)
    out["grid"] = rows
    for r in rows: print("C,gamma,train,test,SV", r)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    plot_boundary(ax, mine, Xtr, ytr, f"RBF SVM (noldan), test acc={out['moons']['acc_mine']:.3f}")
    fig.tight_layout(); fig.savefig(FIG / "qaror_chegarasi_moons.png"); plt.close(fig)

    # 4) digits (0 vs qolganlar emas: 10 sinf -> bitta-qarshi-hammasi emas; 3 vs 8 qiyin juft)
    Xd, yd = load_digits(return_X_y=True)
    mask = np.isin(yd, [3, 8]); Xd, yd = Xd[mask], yd[mask]
    Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=.3, random_state=0, stratify=yd)
    sc = StandardScaler().fit(Xtr); Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    gam = 1.0 / (Xtr_s.shape[1] * Xtr_s.var())
    t = time.time(); mine = SVC(C=10, kernel="rbf", gamma=gam).fit(Xtr_s, ytr); tm = time.time() - t
    sk = SkSVC(C=10, kernel="rbf", gamma=gam, tol=1e-4).fit(Xtr_s, ytr)
    out["digits"] = dict(acc_mine=mine.score(Xte_s, yte), acc_sk=sk.score(Xte_s, yte),
                         dual_mine=mine.dual_obj_, nsv_mine=len(mine.support_), nsv_sk=len(sk.support_), sec=tm,
                         agree=float((mine.predict(Xte_s) == sk.predict(Xte_s)).mean()))
    print("DIGITS 3vs8", out["digits"])
    pred = mine.predict(Xte_s)
    cm = np.array([[((yte == a) & (pred == b)).sum() for b in (3, 8)] for a in (3, 8)])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for (i, j), v in np.ndenumerate(cm): ax.text(j, i, v, ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["3", "8"]); ax.set_yticks([0, 1], ["3", "8"])
    ax.set_xlabel("bashorat"); ax.set_ylabel("haqiqiy"); ax.set_title("Digits 3 vs 8: chalkashlik matritsasi", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "chalkashlik.png"); plt.close(fig)
    return out


if __name__ == "__main__":
    main()
