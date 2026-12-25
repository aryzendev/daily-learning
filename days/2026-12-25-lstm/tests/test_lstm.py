import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import torch
from lstm import LSTM, RNN, sigmoid
from task import SeqClassifier, train, make_data

B, T, D, H = 3, 7, 4, 5


def torch_lstm_from(m):
    t = torch.nn.LSTM(D, H, batch_first=True).double()
    with torch.no_grad():
        t.weight_ih_l0.copy_(torch.tensor(m.Wx.T)); t.weight_hh_l0.copy_(torch.tensor(m.Wh.T))
        t.bias_ih_l0.copy_(torch.tensor(m.b)); t.bias_hh_l0.zero_()
    return t


def test_sigmoid_barqaror_va_shakllar():
    assert np.isfinite(sigmoid(np.array([-1000., 0., 1000.]))).all()
    assert sigmoid(np.array([0.]))[0] == 0.5
    m = LSTM(D, H, 0); X = np.random.default_rng(0).normal(size=(B, T, D))
    assert m.forward(X).shape == (B, T, H)


def test_lstm_forward_torch_bilan_mos():
    m = LSTM(D, H, 1, forget_bias=0.7); m.b += np.random.default_rng(9).normal(size=m.b.shape) * .3
    X = np.random.default_rng(2).normal(size=(B, T, D))
    ref, _ = torch_lstm_from(m)(torch.tensor(X))
    np.testing.assert_allclose(m.forward(X), ref.detach().numpy(), atol=1e-10)


def test_lstm_backward_autograd_bilan_mos():
    m = LSTM(D, H, 3, 1.0); m.b += np.random.default_rng(9).normal(size=m.b.shape) * .3
    rng = np.random.default_rng(4); X = rng.normal(size=(B, T, D)); dH = rng.normal(size=(B, T, H))
    m.forward(X); dX, g, _ = m.backward(dH)
    t = torch_lstm_from(m); Xt = torch.tensor(X, requires_grad=True)
    out, _ = t(Xt); (out * torch.tensor(dH)).sum().backward()
    np.testing.assert_allclose(dX, Xt.grad.numpy(), atol=1e-9)
    np.testing.assert_allclose(g["Wx"], t.weight_ih_l0.grad.numpy().T, atol=1e-9)
    np.testing.assert_allclose(g["Wh"], t.weight_hh_l0.grad.numpy().T, atol=1e-9)
    np.testing.assert_allclose(g["b"], t.bias_ih_l0.grad.numpy(), atol=1e-9)


def test_rnn_forward_backward_torch_bilan_mos():
    m = RNN(D, H, 5); rng = np.random.default_rng(6)
    X = rng.normal(size=(B, T, D)); dH = rng.normal(size=(B, T, H))
    t = torch.nn.RNN(D, H, batch_first=True).double()
    with torch.no_grad():
        t.weight_ih_l0.copy_(torch.tensor(m.Wx.T)); t.weight_hh_l0.copy_(torch.tensor(m.Wh.T))
        t.bias_ih_l0.copy_(torch.tensor(m.b)); t.bias_hh_l0.zero_()
    Xt = torch.tensor(X, requires_grad=True); out, _ = t(Xt); (out * torch.tensor(dH)).sum().backward()
    np.testing.assert_allclose(m.forward(X), out.detach().numpy(), atol=1e-10)
    dX, g, _ = m.backward(dH)
    np.testing.assert_allclose(dX, Xt.grad.numpy(), atol=1e-9)
    np.testing.assert_allclose(g["Wh"], t.weight_hh_l0.grad.numpy().T, atol=1e-9)


def test_lstm_gradient_oqimi_rnn_dan_kuchli():
    X, y = make_data(32, 40, seed=1)
    fr = SeqClassifier(RNN(4, 32, 0), 4).loss_grads(X, y)[3]
    fl = SeqClassifier(LSTM(4, 32, 0, 3.0), 4).loss_grads(X, y)[3]
    assert fl[0] / fl[-1] > 100 * fr[0] / fr[-1]


def test_lstm_oqitish_yoqotish_kamayadi_va_aniqlik_yuqori():
    m = SeqClassifier(LSTM(4, 16, 0, 3.0), 4)
    h = train(m, 10, steps=250, lr=0.02)
    assert np.mean(h["loss"][-10:]) < 0.3 * np.mean(h["loss"][:10])
    assert h["val_acc"][-1][1] > 0.95
