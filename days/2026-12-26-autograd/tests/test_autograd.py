import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autograd import Tensor, MLP, cross_entropy, numerical_grad  # noqa


def test_zanjir_qoidasi_qolda_hisob():
    # f = (x*y + y)**2 ; df/dx = 2(xy+y)*y ; df/dy = 2(xy+y)*(x+1)
    x, y = Tensor(2.0, True), Tensor(3.0, True)
    ((x * y + y) ** 2).backward()
    assert abs(x.grad - 2 * 9 * 3) < 1e-12 and abs(y.grad - 2 * 9 * 3) < 1e-12


def test_bir_tugun_ikki_marta_ishlatilsa_gradient_qoshiladi():
    x = Tensor(3.0, True)
    (x * x + x).backward()          # 2x + 1 = 7
    assert abs(x.grad - 7.0) < 1e-12


def test_sonli_gradient_bilan_mos():
    r = np.random.default_rng(1)
    W0, b0, X = r.normal(size=(3, 4)), r.normal(size=(1, 4)), r.normal(size=(5, 3))
    y = np.array([0, 1, 2, 3, 1])

    def f(Wv):
        return cross_entropy((Tensor(X) @ Tensor(Wv) + Tensor(b0)).tanh(), y).data.item()
    W = Tensor(W0.copy(), True)
    cross_entropy((Tensor(X) @ W + Tensor(b0)).tanh(), y).backward()
    assert np.abs(W.grad - numerical_grad(f, W0.copy())).max() < 1e-7


def test_torch_bilan_mos_broadcast_va_matmul():
    r = np.random.default_rng(2)
    A, B, b = r.normal(size=(4, 3)), r.normal(size=(3, 5)), r.normal(size=(1, 5))
    ta, tb, tc = Tensor(A, True), Tensor(B, True), Tensor(b, True)
    ((ta @ tb + tc).relu() ** 2).mean().backward()
    pa, pb, pc = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (A, B, b)]
    ((pa @ pb + pc).relu() ** 2).mean().backward()
    for mine, ref in ((ta, pa), (tb, pb), (tc, pc)):
        assert mine.grad.shape == ref.shape
        assert np.abs(mine.grad - ref.grad.numpy()).max() < 1e-12


def test_cross_entropy_barqaror_va_torch_bilan_mos():
    z = np.array([[1000.0, 0.0, -1000.0], [1.0, 2.0, 3.0]])
    y = np.array([0, 2])
    t = Tensor(z, True)
    L = cross_entropy(t, y)
    L.backward()
    ref = torch.nn.functional.cross_entropy(torch.tensor(z, requires_grad=True), torch.tensor(y))
    assert np.isfinite(L.data) and abs(L.data - ref.item()) < 1e-12


def test_mlp_loss_kamayadi_va_aniqlik_yuqori():
    from sklearn.datasets import make_moons
    X, y = make_moons(300, noise=0.15, random_state=0)
    net = MLP([2, 16, 16, 2], seed=0)
    losses = []
    for _ in range(300):
        net.zero_grad()
        L = cross_entropy(net(X), y)
        L.backward(); net.sgd_step(0.3); losses.append(L.data.item())
    assert losses[-1] < 0.5 * losses[0]
    assert (net(X).data.argmax(1) == y).mean() > 0.93
