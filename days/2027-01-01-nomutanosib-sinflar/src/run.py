"""Firibgarlikni aniqlash: nomutanosib sinflar bo'yicha end-to-end tajriba."""
import json, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from imbalance import (average_precision, best_threshold, brier, expected_cost, make_fraud_data,
                       precision_recall_curve, prf_at, random_oversample, reliability, roc_auc, smote)

FIG = Path(__file__).parent.parent / "figures"
SEED = 0
C_FP, C_FN = 1.0, 50.0


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def main():
    t0 = time.time()
    X, y = make_fraud_data(60000, SEED)
    Xv = X.values
    print(f"n={len(y)}, firibgarlik ulushi={y.mean():.4f}, soni={y.sum()}")
    Xtr, Xtmp, ytr, ytmp = train_test_split(Xv, y, test_size=0.4, stratify=y, random_state=SEED)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=SEED)
    res = {"n": len(y), "fraud_rate": float(y.mean()), "n_fraud_train": int(ytr.sum())}

    # 1) Aniqlik (accuracy) paradoksi
    res["acc_dummy"] = float(1 - yte.mean())

    # 2) Modellar
    models, scores = {}, {}
    m = lr().fit(Xtr, ytr); models["LogReg"] = m
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")).fit(Xtr, ytr)
    models["LogReg balanced"] = m
    Xo, yo = random_oversample(Xtr, ytr, SEED); models["LogReg oversample"] = lr().fit(Xo, yo)
    Xs, ys = smote(Xtr, ytr, 5, SEED); models["LogReg SMOTE"] = lr().fit(Xs, ys)
    models["HistGB"] = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=SEED).fit(Xtr, ytr)
    models["HistGB balanced"] = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, class_weight="balanced", random_state=SEED).fit(Xtr, ytr)
    tab = {}
    for name, mod in models.items():
        sv = mod.predict_proba(Xva)[:, 1]; st = mod.predict_proba(Xte)[:, 1]
        scores[name] = (sv, st)
        p, r, f1, tp, fp, fn = prf_at(yte, st, 0.5)
        thr = best_threshold(yva, sv, C_FP, C_FN)
        tab[name] = dict(
            roc_auc=roc_auc(yte, st), ap=average_precision(yte, st),
            acc05=float(((st >= 0.5) == yte).mean()), prec05=p, rec05=r, f1_05=f1,
            thr_cost=thr, cost05=expected_cost(yte, st, 0.5, C_FP, C_FN),
            cost_opt=expected_cost(yte, st, thr, C_FP, C_FN),
            brier=brier(yte, st),
        )
        print(f"{name:20s} AUC={tab[name]['roc_auc']:.4f} AP={tab[name]['ap']:.4f} "
              f"P/R@0.5={p:.2f}/{r:.2f} cost@0.5={tab[name]['cost05']:.0f} "
              f"thr*={thr:.3f} cost*={tab[name]['cost_opt']:.0f} brier={tab[name]['brier']:.4f}")
    res["models"] = tab
    res["cost_no_model"] = float(C_FN * yte.sum())     # hech narsa bloklamasak
    print("Modelsiz xarajat:", res["cost_no_model"])

    # 3) Kutubxona bilan solishtirish (noldan yozilgan metrikalar)
    st = scores["LogReg"][1]
    res["diff_auc"] = abs(roc_auc(yte, st) - roc_auc_score(yte, st))
    res["diff_ap"] = abs(average_precision(yte, st) - average_precision_score(yte, st))
    print("metrika farqlari:", res["diff_auc"], res["diff_ap"])

    # 4) Ma'lumot sizib chiqishi: SMOTE'ni CV'dan OLDIN qo'llash vs to'g'ri (fold ichida)
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    Xs_all, ys_all = smote(Xv, y, 5, SEED)
    # noto'g'ri: oversampling butun ma'lumotda, keyin CV (sintetik nuqtalar val qismiga "sizadi")
    skf_bad = StratifiedKFold(5, shuffle=True, random_state=SEED)
    bad = []
    for a, b in skf_bad.split(Xs_all, ys_all):
        mod = HistGradientBoostingClassifier(max_iter=100, random_state=SEED).fit(Xs_all[a], ys_all[a])
        b = b[b < len(y)]          # faqat ASL qatorlarda baholaymiz (sintetiklarda emas)
        bad.append(average_precision(ys_all[b], mod.predict_proba(Xs_all[b])[:, 1]))
    good = []
    for a, b in skf.split(Xv, y):
        Xa, ya = smote(Xv[a], y[a], 5, SEED)
        mod = HistGradientBoostingClassifier(max_iter=100, random_state=SEED).fit(Xa, ya)
        good.append(average_precision(y[b], mod.predict_proba(Xv[b])[:, 1]))
    res["leak_bad_ap"] = float(np.mean(bad)); res["leak_good_ap"] = float(np.mean(good))
    print(f"CV AP: noto'g'ri (sizish) {np.mean(bad):.3f} vs to'g'ri {np.mean(good):.3f}")

    # 5) Kalibratsiya: class_weight ehtimollarni buzadi
    for name in ["LogReg", "LogReg balanced"]:
        p = scores[name][1]
        res[f"mean_pred_{name}"] = float(p.mean())
    res["true_rate_test"] = float(yte.mean())
    print("o'rtacha bashorat:", res["mean_pred_LogReg"], res["mean_pred_LogReg balanced"], "haqiqiy:", yte.mean())

    # ---------------- grafiklar
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3})
    # (a) aniqlik paradoksi va ROC vs PR
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in ["LogReg", "LogReg balanced", "HistGB"]:
        st = scores[name][1]
        pr, rc, _ = precision_recall_curve(yte, st)
        ax[0].plot(rc, pr, label=f"{name} (AP={tab[name]['ap']:.3f})")
        order = np.argsort(-st); ys_ = yte[order]
        tpr = np.r_[0, np.cumsum(ys_) / ys_.sum()]; fpr = np.r_[0, np.cumsum(1 - ys_) / (1 - ys_).sum()]
        ax[1].plot(fpr, tpr, label=f"{name} (AUC={tab[name]['roc_auc']:.3f})")
    ax[0].axhline(yte.mean(), color="gray", ls="--", label=f"tasodifiy = {yte.mean():.3f}")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="PR egri chizig'i"); ax[0].legend(fontsize=8)
    ax[1].plot([0, 1], [0, 1], "--", color="gray"); ax[1].set(xlabel="FPR", ylabel="TPR", title="ROC egri chizig'i")
    ax[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "pr_roc.png"); plt.close(fig)

    # (b) xarajat vs chegara
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    sv, st = scores["LogReg"]
    ts = np.linspace(0.001, 0.6, 300)
    ax.plot(ts, [expected_cost(yva, sv, t, C_FP, C_FN) for t in ts], label="validatsiya")
    ax.plot(ts, [expected_cost(yte, st, t, C_FP, C_FN) for t in ts], label="test")
    thr = tab["LogReg"]["thr_cost"]
    ax.axvline(thr, color="r", ls="--", label=f"tanlangan chegara={thr:.3f}")
    ax.axvline(0.5, color="gray", ls=":", label="standart 0.5")
    ax.set(xlabel="chegara", ylabel="jami xarajat", title="Chegarani xarajat bo'yicha tanlash (LogReg)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "xarajat_chegara.png"); plt.close(fig)

    # (c) kalibratsiya
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for name in ["LogReg", "LogReg balanced"]:
        mp, fy = reliability(yte, scores[name][1], 8)
        ax.plot(mp, fy, "o-", label=f"{name} (Brier={tab[name]['brier']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray"); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlabel="bashorat ehtimoli", ylabel="haqiqiy ulush", title="Kalibratsiya (log-log)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "kalibratsiya.png"); plt.close(fig)

    # (d) SMOTE — 2D tasvir (log_amount, dist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    cols = [0, 3]
    ax[0].scatter(Xtr[ytr == 0][:600, cols[0]], Xtr[ytr == 0][:600, cols[1]], s=6, alpha=.4, label="oddiy")
    ax[0].scatter(Xtr[ytr == 1][:, cols[0]], Xtr[ytr == 1][:, cols[1]], s=14, c="r", label="firibgarlik")
    ax[0].set(title="Asl train", xlabel="log_amount", ylabel="dist"); ax[0].legend(fontsize=8)
    Xsm, ysm = smote(Xtr, ytr, 5, SEED); new = Xsm[len(ytr):]
    ax[1].scatter(Xtr[ytr == 0][:600, cols[0]], Xtr[ytr == 0][:600, cols[1]], s=6, alpha=.4)
    ax[1].scatter(Xtr[ytr == 1][:, cols[0]], Xtr[ytr == 1][:, cols[1]], s=14, c="r", label="asl musbat")
    ax[1].scatter(new[:600, cols[0]], new[:600, cols[1]], s=6, c="orange", alpha=.5, label="SMOTE sintetik")
    ax[1].set(title="SMOTE'dan keyin", xlabel="log_amount"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "smote.png"); plt.close(fig)

    # (e) sizish
    fig, ax = plt.subplots(figsize=(5, 3.8))
    ax.bar(["noto'g'ri\n(SMOTE→CV)", "to'g'ri\n(CV ichida SMOTE)"], [res["leak_bad_ap"], res["leak_good_ap"]], color=["#d62728", "#2ca02c"])
    ax.set(ylabel="CV AP", title="Ma'lumot sizib chiqishi"); fig.tight_layout(); fig.savefig(FIG / "sizish.png"); plt.close(fig)

    res["seconds"] = time.time() - t0
    (Path(__file__).parent.parent / "results.json").write_text(json.dumps(res, indent=1))
    print(f"tugadi: {res['seconds']:.1f} s")


if __name__ == "__main__":
    main()
