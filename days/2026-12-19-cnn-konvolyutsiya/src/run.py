"""Tajribalar: CNN vs MLP (digits 8x8), siljitilgan rasmlarda chidamlilik, grafiklar."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

from cnn import build_cnn, build_mlp, n_params, train, predict, accuracy, Conv2d

FIG = Path(__file__).resolve().parent.parent / "figures"


def load(seed=0):
    d = load_digits()
    X = (d.images / 16.0)[:, None]  # (N, 1, 8, 8), 0..1
    Xtr, Xte, ytr, yte = train_test_split(X, d.target, test_size=0.3, random_state=seed, stratify=d.target)
    mu, sd = Xtr.mean(), Xtr.std()  # statistika faqat train'dan (data leakage yo'q)
    return (Xtr - mu) / sd, (Xte - mu) / sd, ytr, yte, mu, sd


def shift(X, dx, dy, fill):
    """Rasmni (dx, dy) piksel siljitish; bo'sh joy fon qiymati bilan to'ldiriladi."""
    out = np.full_like(X, fill)
    h, w = X.shape[2:]
    out[:, :, max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        X[:, :, max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def main():
    Xtr, Xte, ytr, yte, mu, sd = load()
    fon = (0 - mu) / sd
    res = {}
    t0 = time.time()
    cnn, mlp = build_cnn(0), build_mlp(0, hidden=100)
    res["params"] = {"cnn": n_params(cnn), "mlp": n_params(mlp)}
    h_cnn = train(cnn, Xtr, ytr, Xte, yte, epochs=25, lr=5e-3)
    h_mlp = train(mlp, Xtr, ytr, Xte, yte, epochs=25, lr=5e-3)
    res["time_s"] = round(time.time() - t0, 1)
    res["test_acc"] = {"cnn": accuracy(cnn, Xte, yte), "mlp": accuracy(mlp, Xte, yte)}
    # siljitish: o'qitishda ko'rilmagan holat
    res["shift_acc"] = {}
    for dx in (0, 1, 2):
        Xs = shift(Xte, dx, 0, fon)
        res["shift_acc"][str(dx)] = {"cnn": accuracy(cnn, Xs, yte), "mlp": accuracy(mlp, Xs, yte)}
    print(json.dumps(res, indent=1))
    (FIG.parent / "run.log").write_text(json.dumps(res, indent=1))

    # 1) o'qitish egri chiziqlari
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(h_cnn["loss"], label="CNN"); ax[0].plot(h_mlp["loss"], label="MLP")
    ax[0].set(xlabel="epoxa", ylabel="o'qitish yo'qotishi", title="Yo'qotish (loss)"); ax[0].legend()
    ax[1].plot(h_cnn["te_acc"], label="CNN test"); ax[1].plot(h_mlp["te_acc"], label="MLP test")
    ax[1].plot(h_cnn["tr_acc"], "--", label="CNN train"); ax[1].plot(h_mlp["tr_acc"], "--", label="MLP train")
    ax[1].set(xlabel="epoxa", ylabel="aniqlik", title="Aniqlik (accuracy)", ylim=(0.8, 1.01)); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "oqitish_egri.png", dpi=130); plt.close(fig)

    # 2) 1-qatlam filtrlari
    W = cnn.layers[0].W[:, 0]
    fig, axs = plt.subplots(1, len(W), figsize=(1.6 * len(W), 2.0))
    for a, w in zip(axs, W):
        a.imshow(w, cmap="RdBu", vmin=-abs(W).max(), vmax=abs(W).max()); a.axis("off")
    fig.suptitle("1-qatlam o'rgangan 3x3 filtrlar", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "filtrlar.png", dpi=130); plt.close(fig)

    # 3) feature map'lar
    i = 0
    x = Xte[i:i + 1]
    fm = cnn.layers[1].forward(cnn.layers[0].forward(x))[0]
    fig, axs = plt.subplots(1, len(fm) + 1, figsize=(1.6 * (len(fm) + 1), 2.0))
    axs[0].imshow(x[0, 0], cmap="gray"); axs[0].set_title(f"kirish ({yte[i]})", fontsize=8); axs[0].axis("off")
    for k, (a, m) in enumerate(zip(axs[1:], fm)):
        a.imshow(m, cmap="viridis"); a.set_title(f"xarita {k}", fontsize=8); a.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "feature_maps.png", dpi=130); plt.close(fig)

    # 4) chalkashlik matritsasi
    cm = confusion_matrix(yte, predict(cnn, Xte))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm).plot(ax=ax, colorbar=False); ax.set_title("CNN chalkashlik matritsasi (test)")
    fig.tight_layout(); fig.savefig(FIG / "chalkashlik.png", dpi=130); plt.close(fig)

    # 5) siljitishga chidamlilik
    fig, ax = plt.subplots(figsize=(5, 3.6))
    xs = [0, 1, 2]
    ax.plot(xs, [res["shift_acc"][str(s)]["cnn"] for s in xs], "o-", label="CNN")
    ax.plot(xs, [res["shift_acc"][str(s)]["mlp"] for s in xs], "s-", label="MLP")
    ax.set(xlabel="gorizontal siljish (piksel)", ylabel="test aniqligi", title="Siljitishga chidamlilik"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "siljish.png", dpi=130); plt.close(fig)

    # 6) konvolyutsiya sxemasi (qo'lda hisob misoli)
    from matplotlib import rcParams
    x = np.array([[1, 2, 0, 1], [0, 1, 3, 1], [2, 1, 0, 0], [1, 0, 1, 2]], float)
    k = np.array([[1, 0], [0, -1]], float)
    out = np.array([[(x[i:i + 2, j:j + 2] * k).sum() for j in range(3)] for i in range(3)])
    fig, axs = plt.subplots(1, 3, figsize=(9, 3))
    for a, m, t in zip(axs, (x, k, out), ("kirish 4x4", "yadro 2x2", "chiqish 3x3")):
        a.imshow(m, cmap="Blues"); a.set_title(t); a.axis("off")
        for (r, c), v in np.ndenumerate(m):
            a.text(c, r, f"{v:g}", ha="center", va="center")
    fig.tight_layout(); fig.savefig(FIG / "konvolyutsiya_misol.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
