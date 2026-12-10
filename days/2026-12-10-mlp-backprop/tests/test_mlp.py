import sys
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from data import load
from mlp import MLP, softmax
import torch_mlp

SIZES = [64, 32, 10]


@pytest.fixture(scope="module")
def data():
    return load()


def test_shakllar(data):
    Xtr, ytr, _, _ = data
    m = MLP(SIZES)
    p = m.forward(Xtr[:7])
    assert p.shape == (7, 10)
    assert np.allclose(p.sum(1), 1)
    gW, gb = m.backward(ytr[:7])
    assert [g.shape for g in gW] == [w.shape for w in m.W]
    assert [g.shape for g in gb] == [b.shape for b in m.b]


def test_softmax_barqaror():
    p = softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert np.isfinite(p).all() and np.isclose(p.sum(), 1)


def test_gradient_autograd_bilan_mos(data):
    Xtr, ytr, _, _ = data
    m = MLP(SIZES, seed=1)
    m.forward(Xtr[:32]); gW, gb = m.backward(ytr[:32])
    tm = torch_mlp.build(SIZES).double()
    lins = torch_mlp.copy_from_numpy(tm, m)
    nn.CrossEntropyLoss()(tm(torch.tensor(Xtr[:32])), torch.tensor(ytr[:32])).backward()
    for i, l in enumerate(lins):
        assert np.allclose(gW[i], l.weight.grad.numpy().T, atol=1e-8)
        assert np.allclose(gb[i], l.bias.grad.numpy(), atol=1e-8)


def test_sonli_farq_gradienti(data):
    Xtr, ytr, _, _ = data
    m = MLP([64, 8, 10], seed=2)
    x, y = Xtr[:16], ytr[:16]
    m.forward(x); gW, _ = m.backward(y)
    eps = 1e-5
    for (i, j) in [(0, 0), (5, 3), (20, 7)]:
        m.W[0][i, j] += eps; lp = m.loss(x, y)
        m.W[0][i, j] -= 2 * eps; lm = m.loss(x, y)
        m.W[0][i, j] += eps
        assert abs((lp - lm) / (2 * eps) - gW[0][i, j]) < 1e-6


def test_yoqotish_kamayadi_va_aniqlik_yuqori(data):
    Xtr, ytr, Xte, yte = data
    m = MLP(SIZES, seed=0)
    h = m.fit(Xtr, ytr, epochs=40, lr=0.1)
    assert h["loss"][-1] < 0.3 * h["loss"][0]
    assert (m.predict(Xte) == yte).mean() > 0.94


def test_pytorch_bilan_yaqin_aniqlik(data):
    Xtr, ytr, Xte, yte = data
    m = MLP(SIZES, seed=0)
    m.fit(Xtr, ytr, epochs=40, lr=0.1)
    _, h = torch_mlp.train(SIZES, Xtr, ytr, Xte, yte, epochs=40, lr=0.1)
    assert abs((m.predict(Xte) == yte).mean() - h["val_acc"][-1]) < 0.03
