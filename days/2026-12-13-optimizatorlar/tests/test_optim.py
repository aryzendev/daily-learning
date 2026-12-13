import sys
from pathlib import Path
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from optim import SGD, Momentum, RMSProp, Adam
import mlp


def quad_grad(ps):
    """f = sum(a_i * w_i^2) -- noto'g'ri shartlangan kvadratik funksiya gradienti."""
    a = np.array([1.0, 10.0, 0.1])
    return [2 * a * ps[0]]


def torch_run(make, steps=50):
    w = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
    opt = make([w])
    a = torch.tensor([1.0, 10.0, 0.1], dtype=torch.float64)
    for _ in range(steps):
        opt.zero_grad()
        (a * w ** 2).sum().backward()
        opt.step()
    return w.detach().numpy()


def np_run(opt, steps=50):
    w = [np.array([1.0, -2.0, 3.0])]
    for _ in range(steps):
        opt.step(w, quad_grad(w))
    return w[0]


CASES = [
    ("sgd", lambda: SGD(0.01), lambda p: torch.optim.SGD(p, lr=0.01)),
    ("momentum", lambda: Momentum(0.01, 0.9), lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9)),
    ("nesterov", lambda: Momentum(0.01, 0.9, True), lambda p: torch.optim.SGD(p, lr=0.01, momentum=0.9, nesterov=True)),
    ("rmsprop", lambda: RMSProp(0.01), lambda p: torch.optim.RMSprop(p, lr=0.01, alpha=0.99, eps=1e-8)),
    ("adam", lambda: Adam(0.05), lambda p: torch.optim.Adam(p, lr=0.05)),
]


@pytest.mark.parametrize("name,mine,ref", CASES, ids=[c[0] for c in CASES])
def test_pytorch_bilan_mos(name, mine, ref):
    """Noldan yozilgan optimizator torch.optim bilan 50 qadamdan keyin deyarli bir xil natija beradi."""
    np.testing.assert_allclose(np_run(mine()), torch_run(ref), rtol=1e-6, atol=1e-8)


def test_shakllar_saqlanadi():
    ps = mlp.init_params()
    shapes = [p.shape for p in ps]
    _, g = mlp.loss_and_grads(ps, np.random.default_rng(0).normal(size=(5, 64)), np.arange(5))
    Adam(1e-3).step(ps, g)
    assert [p.shape for p in ps] == shapes


def test_adam_birinchi_qadam_lr_ga_teng():
    """Bias-tuzatish tufayli birinchi qadam ~ lr * sign(g)."""
    w = [np.array([0.0, 0.0])]
    Adam(0.1).step(w, [np.array([3.0, -0.002])])
    np.testing.assert_allclose(w[0], [-0.1, 0.1], atol=1e-4)


def test_gradient_tekshiruvi_sonli_hosila():
    """Qo'lda yozilgan backward sonli gradientga mos (markaziy farq)."""
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(6, 64)), rng.integers(0, 10, 6)
    ps = mlp.init_params()
    _, g = mlp.loss_and_grads(ps, X, y)
    p, i, eps = ps[2], (3, 4), 1e-6
    old = p[i]
    p[i] = old + eps; lp, _ = mlp.loss_and_grads(ps, X, y)
    p[i] = old - eps; lm, _ = mlp.loss_and_grads(ps, X, y)
    p[i] = old
    assert abs((lp - lm) / (2 * eps) - g[2][i]) < 1e-6


def test_yoqotish_kamayadi_va_aniqlik_yuqori():
    data = mlp.load()
    _, h = mlp.train(Adam(0.003), epochs=20, data=data)
    assert h["loss"][-1] < 0.3 * h["loss"][0]
    assert h["test_acc"][-1] > 0.95


def test_momentum_vodiyda_sgd_dan_tez():
    """Ill-conditioned kvadratikda impuls SGD'dan kam qadamda ko'proq yaqinlashadi."""
    f = lambda w: float((np.array([1.0, 10.0, 0.1]) * w ** 2).sum())
    assert f(np_run(Momentum(0.01, 0.9), 100)) < f(np_run(SGD(0.01), 100))


def test_takrorlanuvchanlik():
    d = mlp.load()
    a = mlp.train(Adam(0.003), epochs=3, data=d)[1]["loss"]
    b = mlp.train(Adam(0.003), epochs=3, data=d)[1]["loss"]
    assert a == b
