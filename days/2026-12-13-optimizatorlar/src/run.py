"""Asosiy tajriba: 2D landshaftda trayektoriyalar + digits'da optimizatorlar poygasi."""
import sys, time, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from optim import SGD, Momentum, RMSProp, Adam
import mlp

FIG = Path(__file__).parent.parent / "figures"
FIG.mkdir(exist_ok=True)


def valley_grad(w):
    """Rosenbrock'ga o'xshash egri vodiy: f = (1-x)^2 + 5*(y-x^2)^2 gradienti."""
    x, y = w[0][0], w[0][1]
    return [np.array([-2 * (1 - x) - 20 * x * (y - x * x), 10 * (y - x * x)])]


def valley_f(x, y):
    return (1 - x) ** 2 + 5 * (y - x * x) ** 2


def trajectory(opt, steps=300, start=(-1.5, 2.0)):
    w = [np.array(start, float)]
    path = [w[0].copy()]
    for _ in range(steps):
        opt.step(w, valley_grad(w))
        path.append(w[0].copy())
    return np.array(path)


def fig_landscape():
    cfg = {"SGD": SGD(0.01), "Momentum": Momentum(0.005, 0.9), "Nesterov": Momentum(0.005, 0.9, True),
           "RMSProp": RMSProp(0.05), "Adam": Adam(0.1)}
    xs, ys = np.meshgrid(np.linspace(-2, 2, 300), np.linspace(-1, 3, 300))
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.contour(xs, ys, valley_f(xs, ys), levels=np.logspace(-1, 2, 18), colors="lightgray", linewidths=0.8)
    ends = {}
    for (name, o), c in zip(cfg.items(), ["#1f77b4", "#d62728", "#ff7f0e", "#2ca02c", "#9467bd"]):
        p = trajectory(o)
        ax.plot(p[:, 0], p[:, 1], ".-", ms=2, lw=1, color=c, label=name)
        ends[name] = float(valley_f(*p[-1]))
    ax.plot(1, 1, "k*", ms=14, label="minimum (1,1)")
    ax.set_title("Egri vodiyda optimizator trayektoriyalari (300 qadam)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "trayektoriyalar.png", dpi=130); plt.close(fig)
    return ends


def fig_training():
    data = mlp.load()
    cfg = {"SGD (lr=0.1)": SGD(0.1), "Momentum (lr=0.05)": Momentum(0.05, 0.9),
           "Nesterov (lr=0.05)": Momentum(0.05, 0.9, True), "RMSProp (lr=0.003)": RMSProp(0.003),
           "Adam (lr=0.003)": Adam(0.003)}
    res = {}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for name, o in cfg.items():
        t = time.time()
        _, h = mlp.train(o, epochs=30, data=data)
        res[name] = {"final_loss": h["loss"][-1], "test_acc": h["test_acc"][-1], "sec": round(time.time() - t, 1),
                     "loss": h["loss"]}
        axs[0].plot(h["loss"], label=name)
        axs[1].plot(h["test_acc"], label=name)
    axs[0].set_yscale("log"); axs[0].set_title("O'qitish yo'qotishi (loss)"); axs[0].set_xlabel("epoxa")
    axs[1].set_ylim(0.8, 1.0); axs[1].set_title("Test aniqligi"); axs[1].set_xlabel("epoxa")
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "oqitish_egri.png", dpi=130); plt.close(fig)
    return res


def fig_lr_sensitivity():
    data = mlp.load()
    lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    out = {}
    for name, mk in [("SGD", SGD), ("Adam", Adam)]:
        accs = [mlp.train(mk(lr), epochs=15, data=data)[1]["test_acc"][-1] for lr in lrs]
        out[name] = accs
        ax.semilogx(lrs, accs, "o-", label=name)
    ax.set_xlabel("o'qish tezligi (learning rate)"); ax.set_ylabel("test aniqligi (15 epoxa)")
    ax.set_title("O'qish tezligiga sezgirlik"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "lr_sezgirlik.png", dpi=130); plt.close(fig)
    return out


if __name__ == "__main__":
    t0 = time.time()
    r1 = fig_landscape()
    print("Vodiy: oxirgi f qiymati", {k: round(v, 5) for k, v in r1.items()})
    r2 = fig_training()
    for k, v in r2.items():
        print(f"{k:22s} loss={v['final_loss']:.4f} test_acc={v['test_acc']:.4f} ({v['sec']}s)")
    r3 = fig_lr_sensitivity()
    print("LR sezgirlik:", {k: [round(a, 3) for a in v] for k, v in r3.items()})
    print(f"Jami vaqt: {time.time()-t0:.1f}s")
