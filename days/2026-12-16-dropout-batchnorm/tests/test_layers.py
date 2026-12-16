import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from layers import BatchNorm1d, Dropout, Net, Linear, ReLU, Adam, build_mlp, train  # noqa: E402
from run import load  # noqa: E402


def test_bn_forward_train_va_eval_torchga_mos():
    rng = np.random.default_rng(0)
    x = rng.normal(2, 3, (32, 5))
    bn, tbn = BatchNorm1d(5), torch.nn.BatchNorm1d(5, dtype=torch.float64)
    for _ in range(3):  # yugurma statistikasi ham mos kelishi uchun bir necha batch
        xb = rng.normal(2, 3, (32, 5))
        np.testing.assert_allclose(bn.forward(xb, True), tbn(torch.tensor(xb)).detach().numpy(), atol=1e-10)
    tbn.eval()
    np.testing.assert_allclose(bn.running_mean, tbn.running_mean.numpy(), atol=1e-10)
    np.testing.assert_allclose(bn.running_var, tbn.running_var.numpy(), atol=1e-10)
    np.testing.assert_allclose(bn.forward(x, False), tbn(torch.tensor(x)).detach().numpy(), atol=1e-10)


def test_bn_backward_autograd_ga_mos():
    rng = np.random.default_rng(1)
    x, dout = rng.normal(size=(16, 4)), rng.normal(size=(16, 4))
    g, b = rng.normal(size=4), rng.normal(size=4)
    bn = BatchNorm1d(4); bn.gamma[...] = g; bn.beta[...] = b
    bn.forward(x, True)
    dx = bn.backward(dout)
    tx = torch.tensor(x, requires_grad=True)
    tbn = torch.nn.BatchNorm1d(4, dtype=torch.float64)
    tbn.weight.data = torch.tensor(g); tbn.bias.data = torch.tensor(b)
    tbn(tx).backward(torch.tensor(dout))
    np.testing.assert_allclose(dx, tx.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(bn.grads[0], tbn.weight.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(bn.grads[1], tbn.bias.grad.numpy(), atol=1e-10)


def test_bn_chiqish_normallashgan():
    x = np.random.default_rng(2).normal(5, 7, (256, 3))
    out = BatchNorm1d(3).forward(x, True)
    np.testing.assert_allclose(out.mean(0), 0, atol=1e-8)
    np.testing.assert_allclose(out.std(0), 1, atol=1e-3)


def test_dropout_matematik_kutilma_saqlanadi():
    d = Dropout(0.4, np.random.default_rng(0))
    x = np.ones((2000, 100))
    out = d.forward(x, True)
    assert abs(out.mean() - 1.0) < 0.01              # E[chiqish] = kirish
    assert abs((out == 0).mean() - 0.4) < 0.01       # ~40% o'chirilgan
    assert set(np.unique(out)) <= {0.0, 1 / 0.6}     # qolganlari 1/(1-p) ga ko'paygan


def test_dropout_eval_identik_va_backward_maskadan():
    d = Dropout(0.5, np.random.default_rng(0))
    x = np.random.default_rng(1).normal(size=(8, 6))
    np.testing.assert_array_equal(d.forward(x, False), x)
    out = d.forward(x, True)
    dout = np.ones_like(x)
    np.testing.assert_array_equal(d.backward(dout) != 0, out != 0)


def test_butun_tarmoq_gradienti_sonli_gradientga_mos():
    rng = np.random.default_rng(3)
    net = build_mlp((6, 8, 3), bn=True, seed=0)
    x, y = rng.normal(size=(10, 6)), rng.integers(0, 3, 10)

    def f():
        lg = net.forward(x, True)
        z = lg - lg.max(1, keepdims=True)
        return (np.log(np.exp(z).sum(1)) - z[np.arange(10), y]).mean()

    net.loss_and_backward(x, y)
    for p, g in zip(net.params, net.grads):
        flat, gf = p.reshape(-1), g.reshape(-1).copy()
        for i in rng.choice(flat.size, min(5, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + 1e-6; fp = f()
            flat[i] = old - 1e-6; fm = f()
            flat[i] = old
            assert gf[i] == pytest.approx((fp - fm) / 2e-6, rel=1e-4, abs=1e-8)


def test_shakllar_va_loss_kamayadi_va_aniqlik_yuqori():
    Xtr, ytr, Xte, yte = load(0, n_train=600)
    net = build_mlp((64, 64, 10), p_drop=0.2, bn=True, seed=0)
    assert net.forward(Xte, False).shape == (len(Xte), 10)
    h = train(net, Adam(1e-3), Xtr, ytr, Xte, yte, epochs=15)
    assert h["tr_loss"][-1] < 0.3 * h["tr_loss"][0]
    assert h["te_acc"][-1] > 0.9


def test_bn_katta_lr_da_barqaror_oddiy_tarmoq_buziladi():
    from layers import SGD
    Xtr, ytr, Xte, yte = load(0, n_train=600)
    acc = {}
    for bn in (False, True):
        h = train(build_mlp((64, 64, 64, 10), bn=bn, seed=0), SGD(0.3), Xtr, ytr, Xte, yte, epochs=10)
        acc[bn] = h["te_acc"][-1]
    assert acc[True] > 0.9 and acc[True] > acc[False]
