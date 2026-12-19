import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cnn import Conv2d, MaxPool2d, build_cnn, build_mlp, softmax_ce, train, accuracy  # noqa: E402
from run import load, shift  # noqa: E402


def test_conv_shakl_va_torch_forward():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 3, 8, 8))
    c = Conv2d(3, 4, 3, 1, rng)
    c.b = rng.normal(size=4)
    out = c.forward(x)
    assert out.shape == (5, 4, 8, 8)
    t = torch.nn.functional.conv2d(torch.tensor(x), torch.tensor(c.W), torch.tensor(c.b), padding=1)
    np.testing.assert_allclose(out, t.numpy(), atol=1e-10)


def test_conv_va_pool_backward_autograd_ga_mos():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 2, 8, 8))
    c, p = Conv2d(2, 3, 3, 1, rng), MaxPool2d()
    out = p.forward(c.forward(x))
    assert out.shape == (4, 3, 4, 4)
    dout = rng.normal(size=out.shape)
    dx = c.backward(p.backward(dout))
    tx, tW, tb = (torch.tensor(a, requires_grad=True) for a in (x, c.W, c.b))
    o = torch.nn.functional.max_pool2d(torch.nn.functional.conv2d(tx, tW, tb, padding=1), 2)
    o.backward(torch.tensor(dout))
    np.testing.assert_allclose(dx, tx.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(c.dW, tW.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(c.db, tb.grad.numpy(), atol=1e-10)


def test_butun_tarmoq_gradienti_torchga_mos():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(6, 1, 8, 8)), rng.integers(0, 10, 6)
    net = build_cnn(3)
    loss, d = softmax_ce(net.forward(x), y)
    net.backward(d)
    ps = [torch.tensor(p.copy(), requires_grad=True) for p in net.params()]
    w1, b1, w2, b2, wl, bl = ps
    F = torch.nn.functional
    h = F.max_pool2d(F.relu(F.conv2d(torch.tensor(x), w1, b1, padding=1)), 2)
    h = F.max_pool2d(F.relu(F.conv2d(h, w2, b2, padding=1)), 2).flatten(1)
    tl = F.cross_entropy(h @ wl + bl, torch.tensor(y))
    tl.backward()
    assert abs(tl.item() - loss) < 1e-10
    for g, tp in zip(net.grads(), ps):
        np.testing.assert_allclose(g, tp.grad.numpy(), atol=1e-9)


def test_yoqotish_kamayadi_va_aniqlik_yuqori():
    Xtr, Xte, ytr, yte, *_ = load()
    net = build_cnn(0)
    h = train(net, Xtr, ytr, Xte, yte, epochs=12, lr=5e-3)
    assert h["loss"][-1] < 0.3 * h["loss"][0]
    assert accuracy(net, Xte, yte) > 0.94


def test_siljitish_shakli_saqlanadi():
    X = np.arange(64.0).reshape(1, 1, 8, 8)
    s = shift(X, 2, 0, -1.0)
    assert s.shape == X.shape and (s[..., :2] == -1).all() and (s[..., 2:] == X[..., :6]).all()
