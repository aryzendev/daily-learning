"""Eksperiment: diabetes ma'lumoti, noldan yozilgan vs scikit-learn + grafiklar."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from linreg import ChiziqliRegressiya, Standartlash, mse, r2

SEED = 42
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")


def main():
    np.random.seed(SEED)
    X, y = load_diabetes(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED)
    sc = Standartlash().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    nrm = ChiziqliRegressiya("normal").fit(Xtr_s, ytr)
    gd = ChiziqliRegressiya("gd", lr=0.1, epochs=1000).fit(Xtr_s, ytr)
    sk = LinearRegression().fit(Xtr_s, ytr)
    rid = ChiziqliRegressiya("normal", alpha=0.1).fit(Xtr_s, ytr)
    skr = Ridge(alpha=0.1 * len(ytr)).fit(Xtr_s, ytr)  # bizning alpha n ga ko'paytirilgan

    natija = {}
    for nom, m in [("Normal tenglama", nrm), ("Gradient tushish", gd), ("sklearn LinearRegression", sk),
                   ("Ridge (noldan, a=0.1)", rid), ("sklearn Ridge", skr)]:
        natija[nom] = (mse(yte, m.predict(Xte_s)), r2(yte, m.predict(Xte_s)))
        print(f"{nom:28s} test MSE={natija[nom][0]:9.2f}  R2={natija[nom][1]:.4f}")
    print("max |w_normal - w_sklearn| =", np.abs(nrm.w[1:] - sk.coef_).max())
    print("max |w_gd - w_normal|      =", np.abs(gd.w - nrm.w).max())

    # 1) loss egri chizig'i
    plt.figure(figsize=(6, 4))
    plt.plot(gd.loss_tarixi)
    plt.yscale("log"); plt.xlabel("Epoch"); plt.ylabel("Yo'qotish (MSE/2), log")
    plt.title("Gradient tushish: yo'qotish kamayishi"); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{FIG}/loss_egri.png", dpi=130); plt.close()

    # 2) 1 ta belgi bo'yicha chiziq (bmi)
    i = 2
    m1 = ChiziqliRegressiya("normal").fit(Xtr_s[:, [i]], ytr)
    xs = np.linspace(Xtr_s[:, i].min(), Xtr_s[:, i].max(), 100)[:, None]
    plt.figure(figsize=(6, 4))
    plt.scatter(Xte_s[:, i], yte, s=14, alpha=.6, label="test nuqtalari")
    plt.plot(xs, m1.predict(xs), "r", lw=2, label="regressiya chizig'i")
    plt.xlabel("BMI (standartlangan)"); plt.ylabel("Kasallik ko'rsatkichi")
    plt.title("Bitta belgi bo'yicha chiziqli regressiya"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{FIG}/chiziq.png", dpi=130); plt.close()

    # 3) Ridge: alpha ga qarab koeffitsiyentlar va test MSE
    alphas = np.logspace(-3, 3, 25)
    koef, xato = [], []
    for a in alphas:
        m = ChiziqliRegressiya("normal", alpha=a).fit(Xtr_s, ytr)
        koef.append(m.w[1:]); xato.append(mse(yte, m.predict(Xte_s)))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].semilogx(alphas, np.array(koef)); ax[0].set_title("Ridge: koeffitsiyentlar qisqarishi")
    ax[0].set_xlabel("alpha"); ax[0].set_ylabel("w")
    ax[1].semilogx(alphas, xato); ax[1].set_title("Test MSE va alpha")
    ax[1].set_xlabel("alpha"); ax[1].set_ylabel("MSE")
    for a_ in ax: a_.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{FIG}/ridge.png", dpi=130); plt.close()

    # 4) bashorat vs haqiqiy
    p = nrm.predict(Xte_s)
    plt.figure(figsize=(5, 5))
    plt.scatter(yte, p, s=14, alpha=.6)
    l = [yte.min(), yte.max()]; plt.plot(l, l, "r--")
    plt.xlabel("Haqiqiy"); plt.ylabel("Bashorat"); plt.title(f"Bashorat vs haqiqiy (R2={r2(yte, p):.3f})")
    plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{FIG}/bashorat.png", dpi=130); plt.close()


if __name__ == "__main__":
    main()
