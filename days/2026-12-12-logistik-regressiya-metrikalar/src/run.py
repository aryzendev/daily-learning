"""Tajribalar: breast_cancer ma'lumotida noldan yozilgan versiya vs scikit-learn + grafiklar."""
import os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from logreg import *

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
SEED = 42


def malumot():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    Xtr, Xte = standartlash(Xtr, Xte)
    return Xtr, Xte, ytr, yte


def asosiy():
    Xtr, Xte, ytr, yte = malumot()
    t = time.time()
    gd = LogisticRegressionGD(lr=0.5, n_iter=2000, lam=0.01).fit(Xtr, ytr)
    nt = LogisticRegressionNewton(n_iter=15, lam=0.01).fit(Xtr, ytr)
    # sklearn: C = 1/(lam*n) bo'lganda bir xil maqsad funksiyasi
    n = len(ytr)
    sk = LogisticRegression(C=1.0 / (0.01 * n), tol=1e-10, max_iter=5000).fit(Xtr, ytr)
    res = {}
    for nom, m in (("GD (noldan)", gd), ("Nyuton (noldan)", nt), ("sklearn", sk)):
        p = m.predict_proba(Xte) if nom.startswith(("GD", "Nyu")) else m.predict_proba(Xte)[:, 1]
        yh = (p >= 0.5).astype(int)
        acc, pr, rc, f1 = prf(yte, yh)
        res[nom] = dict(acc=acc, prec=pr, rec=rc, f1=f1, auc=roc_auc(yte, p), p=p)
    w_diff = np.max(np.abs(gd.w - sk.coef_[0]))
    w_diff_nt = np.max(np.abs(nt.w - sk.coef_[0]))
    print(f"O'qitish vaqti: {time.time()-t:.2f}s")
    for k, v in res.items():
        print(f"{k:16s} acc={v['acc']:.4f} P={v['prec']:.4f} R={v['rec']:.4f} F1={v['f1']:.4f} AUC={v['auc']:.4f}")
    print(f"max|w_GD - w_sk| = {w_diff:.2e};  max|w_Nyuton - w_sk| = {w_diff_nt:.2e}")

    # 1) yo'qotish egri chizig'i
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(gd.tarix, label="Gradient tushish")
    ax[0].plot(nt.tarix, "o-", label="Nyuton (15 qadam)")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("iteratsiya"); ax[0].set_ylabel("yo'qotish (BCE + L2)")
    ax[0].set_title("Yaqinlashish tezligi"); ax[0].legend()
    # 2) ROC
    for nom, c in (("GD (noldan)", "C0"), ("sklearn", "C3")):
        f, t_ = roc_curve(yte, res[nom]["p"])
        ax[1].plot(f, t_, c, ls="-" if nom != "sklearn" else "--",
                   label=f"{nom}, AUC={res[nom]['auc']:.4f}")
    ax[1].plot([0, 1], [0, 1], "k:", label="tasodifiy")
    ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].set_title("ROC egri chizig'i"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "yoqotish_roc.png"), dpi=130); plt.close(fig)

    # 3) chalkashlik matritsasi
    cm = confusion(yte, (res["GD (noldan)"]["p"] >= 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["bashorat 0", "bashorat 1"]); ax.set_yticklabels(["haqiqiy 0", "haqiqiy 1"])
    ax.set_title("Chalkashlik matritsasi"); fig.tight_layout()
    fig.savefig(os.path.join(FIG, "chalkashlik.png"), dpi=130); plt.close(fig)

    # 4) chegara (threshold) bo'yicha precision/recall/F1
    ths = np.linspace(0.02, 0.98, 49)
    P = res["GD (noldan)"]["p"]
    arr = np.array([prf(yte, (P >= t_).astype(int)) for t_ in ths])
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(ths, arr[:, 1], label="precision"); ax.plot(ths, arr[:, 2], label="recall")
    ax.plot(ths, arr[:, 3], label="F1")
    ax.set_xlabel("chegara (threshold)"); ax.legend(); ax.set_title("Chegara tanlovi savdosi")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "chegara.png"), dpi=130); plt.close(fig)
    return res


def nomutanosib():
    """Accuracy tuzog'i: 2% musbat sinf."""
    X, y = make_classification(n_samples=3000, n_features=10, n_informative=5,
                               weights=[0.98, 0.02], class_sep=1.0, flip_y=0.0, random_state=SEED)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=SEED, stratify=y)
    Xtr, Xte = standartlash(Xtr, Xte)
    m = LogisticRegressionGD(lr=0.5, n_iter=1000, lam=0.001).fit(Xtr, ytr)
    p = m.predict_proba(Xte)
    print("\nNomutanosib ma'lumot (musbat ulushi %.1f%%):" % (100 * yte.mean()))
    rows = {"har doim 0": np.zeros_like(yte), "model, t=0.5": (p >= 0.5).astype(int),
            "model, t=0.1": (p >= 0.1).astype(int)}
    for k, yh in rows.items():
        a, pr, rc, f1 = prf(yte, yh)
        print(f"{k:14s} acc={a:.4f} P={pr:.4f} R={rc:.4f} F1={f1:.4f}")
    print(f"ROC-AUC = {roc_auc(yte, p):.4f}")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    nom = list(rows); accs = [prf(yte, rows[k])[0] for k in nom]; f1s = [prf(yte, rows[k])[3] for k in nom]
    x = np.arange(len(nom)); ax.bar(x - 0.2, accs, 0.4, label="accuracy"); ax.bar(x + 0.2, f1s, 0.4, label="F1")
    ax.set_xticks(x); ax.set_xticklabels(nom); ax.legend(); ax.set_title("Accuracy tuzog'i (2% musbat sinf)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "nomutanosib.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    asosiy()
    nomutanosib()
