"""Tajribalar: kichik train to'plamda (overfitting sharoiti) dropout va BN ta'siri, LR sezgirligi, dropout p tanlovi."""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from layers import SGD, Adam, build_mlp, train

FIG = Path(__file__).resolve().parent.parent / "figures"
SIZES = (64, 256, 256, 10)


def load(seed, n_train=300):
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=n_train, random_state=seed, stratify=y)
    # faqat train statistikasi (leakage yo'q). Std'ga pastki chegara: kichik train'da ba'zi piksellar deyarli
    # doimiy bo'ladi, std~0 ga bo'lish test'da portlashga olib keladi (birinchi urinishda test loss ~1e5 chiqqan edi)
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 0.5)
    return (Xtr - mu) / sd, ytr, (Xte - mu) / sd, yte


CONFIGS = {
    "Oddiy": dict(p_drop=0.0, bn=False),
    "Dropout 0.3": dict(p_drop=0.3, bn=False),
    "BatchNorm": dict(p_drop=0.0, bn=True),
    "BN + Dropout 0.3": dict(p_drop=0.3, bn=True),
}


def exp_main(seeds=(0, 1, 2), epochs=100):
    res = {k: [] for k in CONFIGS}
    for s in seeds:
        data = load(s)
        for name, cfg in CONFIGS.items():
            net = build_mlp(SIZES, seed=s, **cfg)
            res[name].append(train(net, Adam(1e-3), *data, epochs=epochs, seed=s))
    return res


def exp_lr(lrs=(0.003, 0.03, 0.3, 1.0), epochs=30, seed=0):
    data = load(seed, n_train=1000)
    out = {"Oddiy": [], "BatchNorm": []}
    for lr in lrs:
        for name, bn in (("Oddiy", False), ("BatchNorm", True)):
            net = build_mlp(SIZES, bn=bn, seed=seed)
            h = train(net, SGD(lr, mu=0.9), *data, epochs=epochs, seed=seed)
            acc = h["te_acc"][-1]
            out[name].append(acc if np.isfinite(h["tr_loss"][-1]) else float("nan"))
    return lrs, out


def exp_p(ps=(0.0, 0.1, 0.3, 0.5, 0.7, 0.9), seeds=(0, 1, 2), epochs=100):
    out = []
    for p in ps:
        accs = []
        for s in seeds:
            data = load(s)
            h = train(build_mlp(SIZES, p_drop=p, seed=s), Adam(1e-3), *data, epochs=epochs, seed=s)
            accs.append(h["te_acc"][-1])
        out.append((np.mean(accs), np.std(accs)))
    return ps, out


if __name__ == "__main__":
    t0 = time.time()
    res = exp_main()
    summary = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, hs in res.items():
        te_loss = np.mean([h["te_loss"] for h in hs], 0)
        tr_loss = np.mean([h["tr_loss"] for h in hs], 0)
        l = ax[0].plot(te_loss, label=name)[0]
        ax[0].plot(tr_loss, "--", color=l.get_color(), alpha=0.5)
        ax[1].plot(np.mean([h["te_acc"] for h in hs], 0), label=name, color=l.get_color())
        accs = [h["te_acc"][-1] for h in hs]
        summary[name] = dict(te_acc_mean=float(np.mean(accs)), te_acc_std=float(np.std(accs)),
                             te_loss_final=float(te_loss[-1]), tr_loss_final=float(tr_loss[-1]),
                             te_loss_min=float(te_loss.min()))
    ax[0].set(xlabel="epoxa", ylabel="loss", title="Test loss (to'liq chiziq) va train loss (punktir)", yscale="log")
    ax[1].set(xlabel="epoxa", ylabel="test aniqligi", title="Test aniqligi (3 seed o'rtachasi)", ylim=(0.8, 1.0))
    ax[0].legend(); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "oqitish_egri.png", dpi=130); plt.close(fig)

    lrs, lr_out = exp_lr()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, v in lr_out.items():
        ax.plot(lrs, v, "o-", label=name)
    ax.set(xscale="log", xlabel="o'qish tezligi (SGD, momentum 0.9)", ylabel="test aniqligi", title="LR sezgirligi (30 epoxa)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "lr_sezgirlik.png", dpi=130); plt.close(fig)

    ps, p_out = exp_p()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.errorbar(ps, [m for m, _ in p_out], [s for _, s in p_out], fmt="o-", capsize=3)
    ax.set(xlabel="dropout ehtimoli p", ylabel="test aniqligi", title="Dropout p tanlovi (3 seed)")
    fig.tight_layout(); fig.savefig(FIG / "dropout_p.png", dpi=130); plt.close(fig)

    summary["lr_sweep"] = {"lrs": list(lrs), **{k: [float(x) for x in v] for k, v in lr_out.items()}}
    summary["p_sweep"] = {"p": list(ps), "mean": [float(m) for m, _ in p_out], "std": [float(s) for _, s in p_out]}
    print(json.dumps(summary, indent=1))
    print(f"vaqt: {time.time() - t0:.1f} s")
