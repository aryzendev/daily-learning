"""End-to-end: ma'lumot -> EDA -> CV bilan model tanlash -> chegara -> test -> grafiklar."""
import sys, time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).parent))
from data import clean, make_churn_data
from pipeline import best_threshold, make_models, make_pipeline

FIG = Path(__file__).resolve().parent.parent / "figures"
SEED = 0


def main():
    t0 = time.time()
    raw = make_churn_data(seed=SEED)
    df = clean(raw)
    print(f"Xom: {raw.shape}, tozalangan: {df.shape}, churn ulushi: {df.churn.mean():.3f}")
    print("Yetishmayotgan qiymatlar:\n", df.isna().sum()[df.isna().sum() > 0].to_string())

    X, y = df.drop(columns="churn"), df["churn"]
    # Test to'plami boshida ajratiladi va oxirigacha tegilmaydi
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.25, stratify=y_tv, random_state=SEED)

    # --- EDA grafigi ---
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    df.groupby("contract", dropna=False).churn.mean().plot.bar(ax=ax[0], color="#2a6fb0")
    ax[0].set_title("Shartnoma turi bo'yicha churn ulushi"); ax[0].set_ylabel("churn ulushi")
    ax[1].hist(df.monthly_charges.dropna(), bins=60, color="#c0504d")
    ax[1].set_title("Oylik to'lov (outlierlar o'ngda)")
    df.isna().mean().plot.bar(ax=ax[2], color="#888"); ax[2].set_title("Yetishmayotgan ulushi")
    plt.tight_layout(); plt.savefig(FIG / "eda.png", dpi=130); plt.close()

    # --- CV bilan model tanlash (faqat train+val ichida) ---
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores = {}
    dummy = cross_val_score(make_pipeline(DummyClassifier(strategy="prior")), X_tr, y_tr, cv=cv, scoring="roc_auc")
    scores["Dummy"] = dummy
    for name, m in make_models(SEED).items():
        scores[name] = cross_val_score(make_pipeline(m), X_tr, y_tr, cv=cv, scoring="roc_auc")
    for k, v in scores.items():
        print(f"CV ROC-AUC {k:13s}: {v.mean():.4f} ± {v.std():.4f}")
    plt.figure(figsize=(6, 3.5))
    plt.boxplot(list(scores.values()), tick_labels=list(scores.keys()))
    plt.ylabel("CV ROC-AUC"); plt.title("5-fold kross-validatsiya"); plt.tight_layout()
    plt.savefig(FIG / "cv_modellar.png", dpi=130); plt.close()

    best_name = max((k for k in scores if k != "Dummy"), key=lambda k: scores[k].mean())
    print("Tanlangan model:", best_name)

    # --- Chegarani validatsiyada tanlash ---
    pipe = make_pipeline(clone(make_models(SEED)[best_name])).fit(X_tr, y_tr)
    thr = best_threshold(y_va, pipe.predict_proba(X_va)[:, 1])
    print(f"Validatsiyada tanlangan chegara: {thr:.2f}")

    # --- Yakuniy: train+val'da qayta o'qitish, test'da bir marta baholash ---
    final = make_pipeline(clone(make_models(SEED)[best_name])).fit(X_tv, y_tv)
    p_te = final.predict_proba(X_te)[:, 1]
    pred = (p_te >= thr).astype(int)
    res = dict(roc_auc=roc_auc_score(y_te, p_te), pr_auc=average_precision_score(y_te, p_te),
               precision=precision_score(y_te, pred), recall=recall_score(y_te, pred),
               f1=f1_score(y_te, pred), f1_at_05=f1_score(y_te, p_te >= 0.5))
    for k, v in res.items():
        print(f"TEST {k}: {v:.4f}")

    # --- Leakage tajribasi: imputer/scaler'ni butun ma'lumotda fit qilish ---
    # (bu yerda ta'sir kichik, lekin tamoyilni ko'rsatadi: test statistikasi train'ga sizadi)
    prep_leak = make_pipeline(clone(make_models(SEED)[best_name])).named_steps["prep"].fit(X)
    Xl_tr, Xl_te = prep_leak.transform(X_tv), prep_leak.transform(X_te)
    m_leak = clone(make_models(SEED)[best_name]).fit(Xl_tr, y_tv)
    auc_leak = roc_auc_score(y_te, m_leak.predict_proba(Xl_te)[:, 1])
    print(f"Leakage'li (noto'g'ri) test ROC-AUC: {auc_leak:.4f}  vs  to'g'ri: {res['roc_auc']:.4f}")

    # --- Grafiklar ---
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    fpr, tpr, _ = roc_curve(y_te, p_te)
    ax[0].plot(fpr, tpr, label=f"AUC={res['roc_auc']:.3f}"); ax[0].plot([0, 1], [0, 1], "k--")
    ax[0].set_title("ROC egri chizig'i (test)"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend()
    ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax[1], colorbar=False)
    ax[1].set_title(f"Chalkashlik matritsasi (chegara={thr:.2f})")
    fp, mp = calibration_curve(y_te, p_te, n_bins=8)
    ax[2].plot(mp, fp, "o-"); ax[2].plot([0, 1], [0, 1], "k--")
    ax[2].set_title("Kalibratsiya"); ax[2].set_xlabel("bashorat ehtimoli"); ax[2].set_ylabel("haqiqiy ulush")
    plt.tight_layout(); plt.savefig(FIG / "baholash.png", dpi=130); plt.close()

    from sklearn.inspection import permutation_importance
    pi = permutation_importance(final, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEED)
    order = np.argsort(pi.importances_mean)
    plt.figure(figsize=(6, 3.5))
    plt.barh(np.array(X.columns)[order], pi.importances_mean[order], xerr=pi.importances_std[order], color="#2a6fb0")
    plt.xlabel("ROC-AUC pasayishi"); plt.title("Permutation importance (test)"); plt.tight_layout()
    plt.savefig(FIG / "muhimlik.png", dpi=130); plt.close()
    for n_, v_ in zip(np.array(X.columns)[order][::-1], np.sort(pi.importances_mean)[::-1]):
        print(f"  muhimlik {n_}: {v_:.4f}")
    print(f"Jami vaqt: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
