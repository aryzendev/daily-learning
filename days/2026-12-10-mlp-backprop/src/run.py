import sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).parent))
from data import load
from mlp import MLP
import torch_mlp

FIG = Path(__file__).parent.parent / "figures"
FIG.mkdir(exist_ok=True)
SIZES = [64, 32, 10]


def main():
    Xtr, ytr, Xte, yte = load()
    t = time.time()
    m = MLP(SIZES, seed=0)
    h = m.fit(Xtr, ytr, epochs=60, lr=0.1, Xv=Xte, yv=yte)
    acc_np = (m.predict(Xte) == yte).mean()
    print(f"NumPy MLP: test aniqligi={acc_np:.4f}, yo'qotish={h['loss'][-1]:.4f}, {time.time()-t:.1f}s")

    model, ht = torch_mlp.train(SIZES, Xtr, ytr, Xte, yte, epochs=60, lr=0.1)
    acc_t = ht["val_acc"][-1]
    print(f"PyTorch MLP: test aniqligi={acc_t:.4f}, yo'qotish={ht['loss'][-1]:.4f}")

    sk = MLPClassifier((32,), solver="sgd", learning_rate_init=0.1, batch_size=64,
                       max_iter=60, random_state=0, momentum=0.0, nesterovs_momentum=False).fit(Xtr, ytr)
    acc_sk = sk.score(Xte, yte)
    print(f"sklearn MLPClassifier: test aniqligi={acc_sk:.4f}")

    # 1) o'qitish egri chizig'i
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h["loss"], label="NumPy (noldan)")
    ax[0].plot(ht["loss"], "--", label="PyTorch")
    ax[0].set_xlabel("epoxa"); ax[0].set_ylabel("train yo'qotish (cross-entropy)")
    ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("Yo'qotish kamayishi")
    ax[1].plot(h["val_acc"], label="NumPy (noldan)")
    ax[1].plot(ht["val_acc"], "--", label="PyTorch")
    ax[1].set_xlabel("epoxa"); ax[1].set_ylabel("test aniqligi"); ax[1].legend()
    ax[1].set_title("Test aniqligi")
    fig.tight_layout(); fig.savefig(FIG / "oqitish_egri.png", dpi=130); plt.close(fig)

    # 2) chalkashlik matritsasi
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix(yte, m.predict(Xte))).plot(ax=ax, colorbar=False)
    ax.set_title("Chalkashlik matritsasi (NumPy MLP)")
    fig.tight_layout(); fig.savefig(FIG / "chalkashlik.png", dpi=130); plt.close(fig)

    # 3) gradient tekshiruvi: NumPy backprop vs PyTorch autograd
    import torch
    from torch import nn
    xb, yb = Xtr[:64], ytr[:64]
    m.forward(xb); gW, gb = m.backward(yb)
    tm = torch_mlp.build(SIZES).double()
    lins = torch_mlp.copy_from_numpy(tm, m)
    nn.CrossEntropyLoss()(tm(torch.tensor(xb)), torch.tensor(yb)).backward()
    errs = [np.abs(gW[i] - l.weight.grad.numpy().T).max() for i, l in enumerate(lins)]
    print("Maks. gradient farqi (NumPy vs autograd):", [f"{e:.2e}" for e in errs])

    # 4) turli o'rganish tezligi (learning rate)
    fig, ax = plt.subplots(figsize=(6, 4))
    for lr in (0.001, 0.01, 0.1, 0.5):
        hh = MLP(SIZES, seed=0).fit(Xtr, ytr, epochs=30, lr=lr)
        ax.plot(hh["loss"], label=f"lr={lr}")
    ax.set_yscale("log"); ax.set_xlabel("epoxa"); ax.set_ylabel("yo'qotish"); ax.legend()
    ax.set_title("O'rganish tezligining ta'siri")
    fig.tight_layout(); fig.savefig(FIG / "lr_taqqoslash.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
