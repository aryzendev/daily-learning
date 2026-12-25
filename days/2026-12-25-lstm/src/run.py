"""Tajribalar: (1) gradient oqimi, (2) RNN vs LSTM uzoq xotirada, (3) unutish darvozasi bias ablyatsiyasi."""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from lstm import LSTM, RNN
from task import SeqClassifier, train, make_data

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
t0 = time.time()

# (1) O'qitilmagan tarmoqlarda gradient oqimi: dL/dh_t normasi t bo'yicha
T = 40
X, y = make_data(64, T, seed=5)
flows = {}
for name, cell in [("RNN", RNN(4, 32, 0)), ("LSTM (forget bias=1)", LSTM(4, 32, 0, 1.0)), ("LSTM (forget bias=3)", LSTM(4, 32, 0, 3.0))]:
    m = SeqClassifier(cell, 4)
    _, _, _, flow = m.loss_grads(X, y)
    flows[name] = flow / flow[-1]
    print(f"gradient oqimi {name}: t=0 da / t=T-1 da = {flow[0] / flow[-1]:.2e}")
plt.figure(figsize=(6.5, 4))
for k, v in flows.items():
    plt.semilogy(range(T), v, label=k, lw=2)
plt.xlabel("vaqt qadami t"); plt.ylabel("‖dL/dh_t‖ / ‖dL/dh_T‖ (log)")
plt.title("Gradient oqimi: oxirgi qadamdan boshiga (T=40)"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG / "gradient_oqimi.png", dpi=130); plt.close()

# (2) RNN vs LSTM, T o'sganda
Ts = [10, 25, 40]; seeds = [0, 1]; STEPS = 800
res = {"RNN": {}, "LSTM": {}}; curves = {}
for T in Ts:
    for name in ("RNN", "LSTM"):
        accs = []
        for s in seeds:
            cell = RNN(4, 32, s) if name == "RNN" else LSTM(4, 32, s, forget_bias=3.0)
            m = SeqClassifier(cell, 4, seed=s)
            h = train(m, T, steps=STEPS, lr=0.01, seed=s)
            accs.append(h["val_acc"][-1][1]); curves[(name, T, s)] = h
        res[name][T] = accs
        print(f"T={T:2d} {name:4s} val aniqlik (seedlar) = {accs}  [{time.time()-t0:.0f}s]", flush=True)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for a, T in zip(ax, Ts):
    for name, c in (("RNN", "#c0392b"), ("LSTM", "#1a4a7a")):
        for s in seeds:
            l = np.convolve(curves[(name, T, s)]["loss"], np.ones(10) / 10, mode="valid")
            a.plot(l, color=c, alpha=.8, label=name if s == 0 else None)
    a.axhline(np.log(4), color="gray", ls="--", lw=1); a.set_title(f"T={T}"); a.set_xlabel("qadam"); a.grid(alpha=.3)
ax[0].set_ylabel("yo'qotish (tekislangan)"); ax[0].legend()
plt.suptitle("O'qitish egri chiziqlari (kulrang chiziq = tasodifiy taxmin ln4)"); plt.tight_layout()
plt.savefig(FIG / "oqitish_egri.png", dpi=130); plt.close()

plt.figure(figsize=(5.5, 3.8))
for name, c in (("RNN", "#c0392b"), ("LSTM", "#1a4a7a")):
    plt.plot(Ts, [np.mean(res[name][T]) for T in Ts], "o-", color=c, label=name, lw=2)
plt.axhline(.25, color="gray", ls="--", lw=1); plt.ylim(0, 1.05)
plt.xlabel("ketma-ketlik uzunligi T"); plt.ylabel("validatsiya aniqligi"); plt.legend(); plt.grid(alpha=.3)
plt.title("Eslab qolish masofasi"); plt.tight_layout(); plt.savefig(FIG / "aniqlik_vs_T.png", dpi=130); plt.close()

# (3) Unutish darvozasi bias ablyatsiyasi (T=25)
abl = {}
for fb in (0.0, 1.0, 3.0):
    m = SeqClassifier(LSTM(4, 32, 0, fb), 4)
    h = train(m, 25, steps=STEPS, lr=0.01, seed=0)
    abl[fb] = h["val_acc"][-1][1]
    print(f"forget bias={fb}: T=25 val aniqlik = {abl[fb]:.3f}  [{time.time()-t0:.0f}s]", flush=True)
plt.figure(figsize=(4.5, 3.6)); plt.bar([str(k) for k in abl], list(abl.values()), color="#1a4a7a")
plt.axhline(.25, color="gray", ls="--"); plt.xlabel("unutish darvozasi bias'i"); plt.ylabel("val aniqlik (T=25)")
plt.title("Unutish darvozasi bias ablyatsiyasi"); plt.tight_layout(); plt.savefig(FIG / "forget_bias.png", dpi=130); plt.close()

# formula rasmi
fig = plt.figure(figsize=(7, 3.3)); fig.patch.set_facecolor("white")
lines = [r"$i_t=\sigma(x_tW_{xi}+h_{t-1}W_{hi}+b_i)\quad f_t=\sigma(x_tW_{xf}+h_{t-1}W_{hf}+b_f)$",
         r"$g_t=\tanh(x_tW_{xg}+h_{t-1}W_{hg}+b_g)\quad o_t=\sigma(x_tW_{xo}+h_{t-1}W_{ho}+b_o)$",
         r"$c_t=f_t\odot c_{t-1}+i_t\odot g_t$", r"$h_t=o_t\odot\tanh(c_t)$",
         r"$\partial c_t/\partial c_{t-1}=f_t\;$ (xotira bo'ylab gradient yo'li)"]
for k, s in enumerate(lines):
    fig.text(.05, .88 - k * .19, s, fontsize=13)
plt.savefig(FIG / "formula.png", dpi=130); plt.close()
print(f"jami vaqt: {time.time()-t0:.0f}s")
