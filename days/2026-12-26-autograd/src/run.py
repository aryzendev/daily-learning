"""Tajribalar: (1) har bir amal gradienti torch bilan, (2) sonli gradient (eps U-egri),
(3) autograd MLP o'qitish vs torch, (4) qaror chegarasi."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autograd import Tensor, MLP, cross_entropy, numerical_grad

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
res = {}
rng = np.random.default_rng(0)

# ---------- 1. Har bir amal: bizning gradient vs torch ----------
ops = {
    "add/mul": (lambda t: (t * t + t * 3.0 + 1.0).sum()),
    "sub/div": (lambda t: ((t - 2.0) / (t * t + 1.5)).sum()),
    "pow": (lambda t: ((t * t + 1.0) ** 1.5).sum()),
    "exp": (lambda t: t.exp().sum()),
    "log": (lambda t: (t * t + 0.5).log().sum()),
    "tanh": (lambda t: t.tanh().sum()),
    "sigmoid": (lambda t: t.sigmoid().sum()),
    "relu": (lambda t: (t.relu() * t).sum()),
    "sum(axis)": (lambda t: (t.sum(axis=1, keepdims=True) ** 2).sum()),
    "mean": (lambda t: (t * t).mean()),
    "logsumexp": (lambda t: t.logsumexp(axis=1, keepdims=False).sum()),
    "matmul": (lambda t: ((t @ t.T()) ** 2).sum()),
    "broadcast": (lambda t: ((t + t.sum(axis=0, keepdims=True)) * t).sum()),
}
x0 = rng.normal(size=(4, 3))
errs = {}
for name, f in ops.items():
    t = Tensor(x0.copy(), requires_grad=True)
    f(t).backward()
    tt = torch.tensor(x0.copy(), dtype=torch.float64, requires_grad=True)
    # torch tomonda ekvivalent ifoda
    tf = {
        "add/mul": lambda t: (t * t + t * 3.0 + 1.0).sum(),
        "sub/div": lambda t: ((t - 2.0) / (t * t + 1.5)).sum(),
        "pow": lambda t: ((t * t + 1.0) ** 1.5).sum(),
        "exp": lambda t: t.exp().sum(),
        "log": lambda t: (t * t + 0.5).log().sum(),
        "tanh": lambda t: t.tanh().sum(),
        "sigmoid": lambda t: t.sigmoid().sum(),
        "relu": lambda t: (t.relu() * t).sum(),
        "sum(axis)": lambda t: (t.sum(dim=1, keepdim=True) ** 2).sum(),
        "mean": lambda t: (t * t).mean(),
        "logsumexp": lambda t: torch.logsumexp(t, dim=1).sum(),
        "matmul": lambda t: ((t @ t.T) ** 2).sum(),
        "broadcast": lambda t: ((t + t.sum(dim=0, keepdim=True)) * t).sum(),
    }[name]
    tf(tt).backward()
    errs[name] = float(np.abs(t.grad - tt.grad.numpy()).max())
res["op_grad_xato_torch"] = errs
print("amal gradient xatosi (torch bilan):", max(errs.values()))

# ---------- 2. Sonli gradient: eps ning U-egrisi ----------
def f_np(x):
    return np.sum(np.tanh(x) * np.exp(-x ** 2 / 4)) 
xx = rng.normal(size=6)
t = Tensor(xx.copy(), requires_grad=True)
(t.tanh() * (-(t * t) * 0.25).exp()).sum().backward()
analytic = t.grad
epss = 10.0 ** np.arange(-13, 0, 0.5)
fd_err = []
for e in epss:
    g = numerical_grad(f_np, xx.copy(), eps=e)
    fd_err.append(np.abs(g - analytic).max())
res["fd_eng_yaxshi_eps"] = float(epss[int(np.argmin(fd_err))])
res["fd_eng_kichik_xato"] = float(min(fd_err))
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.loglog(epss, fd_err, "o-", color="#1a4a7a")
ax.set_xlabel("qadam eps"); ax.set_ylabel("maks. |sonli − analitik|")
ax.set_title("Sonli gradient: kesish xatosi va yaxlitlash xatosi")
ax.text(0.97, 0.45, "kesish xatosi\n(eps katta)", transform=ax.transAxes, ha="right", color="#a33")
ax.text(0.03, 0.12, "yaxlitlash xatosi\n(eps kichik)", transform=ax.transAxes, color="#a33")
ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIG / "sonli_gradient_eps.png", dpi=130); plt.close(fig)

# ---------- 3. MLP o'qitish: autograd vs torch (bir xil boshlang'ich og'irlik) ----------
X, y = make_moons(n_samples=600, noise=0.2, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
sizes = [2, 16, 16, 2]
net = MLP(sizes, act="tanh", seed=0)
tp = [torch.tensor(p.data.copy(), requires_grad=True) for p in net.params]

def torch_fwd(x):
    h = x
    for k in range(3):
        h = h @ tp[2 * k] + tp[2 * k + 1]
        if k < 2: h = torch.tanh(h)
    return h

lr, epochs = 0.3, 300
Xt_t, yt_t = torch.tensor(Xtr), torch.tensor(ytr)
loss_a, loss_t = [], []
t0 = time.time()
for ep in range(epochs):
    net.zero_grad()
    L = cross_entropy(net(Xtr), ytr)
    L.backward(); net.sgd_step(lr); loss_a.append(float(L.data))
    for p in tp: p.grad = None
    Lt = torch.nn.functional.cross_entropy(torch_fwd(Xt_t), yt_t)
    Lt.backward()
    with torch.no_grad():
        for p in tp: p -= lr * p.grad
    loss_t.append(Lt.item())
res["train_sekund"] = round(time.time() - t0, 2)
res["loss_boshi"], res["loss_oxiri_autograd"], res["loss_oxiri_torch"] = loss_a[0], loss_a[-1], loss_t[-1]
res["loss_egri_maks_farq"] = float(np.abs(np.array(loss_a) - np.array(loss_t)).max())
res["param_maks_farq"] = float(max(np.abs(p.data - q.detach().numpy()).max() for p, q in zip(net.params, tp)))
acc = lambda Xs, ys: float((net(Xs).data.argmax(1) == ys).mean())
res["acc_train"], res["acc_test"] = acc(Xtr, ytr), acc(Xte, yte)
print(json.dumps(res, indent=1, ensure_ascii=False))

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].plot(loss_a, label="bizning autograd", lw=3, alpha=.6, color="#1a4a7a")
axs[0].plot(loss_t, "--", label="torch.autograd", color="#d9534f")
axs[0].set_xlabel("epoxa"); axs[0].set_ylabel("kross-entropiya"); axs[0].legend(); axs[0].grid(alpha=.3)
axs[0].set_title("O'qitish egri chizig'i (bir xil boshlang'ich)")
axs[1].semilogy(np.abs(np.array(loss_a) - np.array(loss_t)) + 1e-18, color="#2a7")
axs[1].set_xlabel("epoxa"); axs[1].set_ylabel("|farq|"); axs[1].set_title("Ikki egri chiziq farqi"); axs[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "oqitish_egri.png", dpi=130); plt.close(fig)

# ---------- 4. Qaror chegarasi ----------
gx, gy = np.meshgrid(np.linspace(-2, 3, 200), np.linspace(-1.5, 2, 200))
grid = np.c_[gx.ravel(), gy.ravel()]
zz = net(grid).data.argmax(1).reshape(gx.shape)
fig, ax = plt.subplots(figsize=(5.5, 4.2))
ax.contourf(gx, gy, zz, alpha=.25, cmap="coolwarm")
ax.scatter(Xte[:, 0], Xte[:, 1], c=yte, cmap="coolwarm", edgecolor="k", s=22)
ax.set_title(f"Autograd MLP qaror chegarasi (test aniqligi {res['acc_test']:.3f})")
fig.tight_layout(); fig.savefig(FIG / "qaror_chegarasi.png", dpi=130); plt.close(fig)

# ---------- 5. Gradient xatosi bar ----------
fig, ax = plt.subplots(figsize=(7, 3.8))
names = list(errs); vals = [max(v, 1e-18) for v in errs.values()]
ax.barh(names, vals, color="#1a4a7a"); ax.set_xscale("log")
ax.set_xlabel("maks. |bizning − torch| gradient"); ax.set_title("Har bir amal uchun gradient mosligi")
fig.tight_layout(); fig.savefig(FIG / "amal_xatolari.png", dpi=130); plt.close(fig)
json.dump(res, open(ROOT / "results.json", "w"), indent=1, ensure_ascii=False)
