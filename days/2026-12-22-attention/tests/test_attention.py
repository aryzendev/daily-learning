import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import torch
import torch.nn.functional as F
from attention import softmax, sdpa_forward, causal_mask, MultiHeadSelfAttention
from model import make_data, AttnModel, TorchMHSA, train


def test_softmax_qatorlar_yigindisi_1_va_barqaror():
    x = np.random.default_rng(0).normal(size=(3, 5)) * 1000      # katta qiymatlar
    p = softmax(x)
    assert p.shape == (3, 5) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12)


def test_sdpa_torch_bilan_mos_maska_bilan_va_maskasiz():
    rng = np.random.default_rng(1)
    Q, K, V = (rng.normal(size=(2, 3, 6, 4)) for _ in range(3))
    for causal in (False, True):
        O, A, _ = sdpa_forward(Q, K, V, causal_mask(6) if causal else None)
        ref = F.scaled_dot_product_attention(*(torch.tensor(z) for z in (Q, K, V)), is_causal=causal).numpy()
        assert O.shape == (2, 3, 6, 4)
        np.testing.assert_allclose(O, ref, atol=1e-10)
        if causal:
            assert np.allclose(np.triu(A, 1), 0)                  # kelajakka qaramaydi


def test_mha_backward_autograd_bilan_mos():
    D, H = 8, 2
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3, 5, D)); dY = rng.normal(size=(3, 5, D))
    m = MultiHeadSelfAttention(D, H, seed=3)
    Y = m.forward(X, causal_mask(5)); dX, g = m.backward(dY)
    t = {k: torch.tensor(getattr(m, k), requires_grad=True) for k in ("Wq", "Wk", "Wv", "Wo")}
    Xt = torch.tensor(X, requires_grad=True)
    sp = lambda Z: Z.view(3, 5, H, D // H).transpose(1, 2)
    Q, K, V = (sp(Xt @ t[k]) for k in ("Wq", "Wk", "Wv"))
    S = Q @ K.transpose(-1, -2) / np.sqrt(D // H)
    S = S.masked_fill(torch.tensor(causal_mask(5)), float("-inf"))
    Yt = (torch.softmax(S, -1) @ V).transpose(1, 2).reshape(3, 5, D) @ t["Wo"]
    Yt.backward(torch.tensor(dY))
    np.testing.assert_allclose(Y, Yt.detach().numpy(), atol=1e-10)
    np.testing.assert_allclose(dX, Xt.grad.numpy(), atol=1e-9)
    for k in t:
        np.testing.assert_allclose(g[k], t[k].grad.numpy(), atol=1e-9)


def test_numpy_va_torch_modul_bir_xil_chiqish():
    D, H = 8, 2
    np_m = MultiHeadSelfAttention(D, H, seed=5)
    tm = TorchMHSA(D, H).double()
    with torch.no_grad():
        for k in ("Wq", "Wk", "Wv", "Wo"):
            getattr(tm, k).weight.copy_(torch.tensor(getattr(np_m, k).T))   # nn.Linear: y = x W^T
    X = np.random.default_rng(6).normal(size=(2, 4, D))
    np.testing.assert_allclose(np_m.forward(X), tm(torch.tensor(X)).detach().numpy(), atol=1e-10)


def test_permutatsiya_ekvivariantligi():
    # pozitsiya kodlashsiz self-attention: tokenlar tartibi o'zgarsa, chiqish ham shunday o'zgaradi
    m = MultiHeadSelfAttention(8, 2, seed=7)
    X = np.random.default_rng(8).normal(size=(1, 6, 8)); p = np.random.default_rng(9).permutation(6)
    np.testing.assert_allclose(m.forward(X)[:, p], m.forward(X[:, p]), atol=1e-10)


def test_shakllar_va_o_qitishda_yo_qotish_kamayadi_va_aniqlik_yuqori():
    Xtr, ytr, _ = make_data(4000, seed=1); Xte, yte, _ = make_data(1000, seed=2)
    torch.manual_seed(0)
    m = AttnModel(32, 2)
    assert m(Xte).shape == (1000, 8)
    h = train(m, Xtr, ytr, Xte, yte, epochs=30)
    assert h["loss"][-1] < 0.2 * h["loss"][0]
    assert h["test_acc"][-1] > 0.9          # tasodifiy = 0.125
