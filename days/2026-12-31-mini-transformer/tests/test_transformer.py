import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import math
import torch
import torch.nn.functional as F
from transformer import (MiniTransformer, MultiHeadSelfAttention, attention, causal_mask, make_batch,
                         sinusoidal_pe, train, evaluate, lm_loss, greedy_generate, VOCAB, SEP)


def test_shakllar_va_batch():
    g = torch.Generator().manual_seed(0)
    tok = make_batch(5, 4, g)
    assert tok.shape == (5, 9) and (tok[:, 4] == SEP).all()
    assert torch.equal(tok[:, 5:], tok[:, :4].flip(1))
    m = MiniTransformer(d=32, h=4, n_layers=2, max_len=16)
    assert m(tok).shape == (5, 9, VOCAB)
    assert sinusoidal_pe(10, 32).shape == (10, 32)


def test_attention_torch_sdpa_bilan_mos():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 7, 8, dtype=torch.double) for _ in range(3))
    mine, w = attention(q, k, v, causal_mask(7))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(mine, ref, atol=1e-12)
    assert torch.allclose(w.sum(-1), torch.ones(2, 3, 7, dtype=torch.double))
    assert (w.triu(1) == 0).all()          # kelajakka e'tibor yo'q


def test_multihead_nn_multiheadattention_bilan_mos():
    torch.manual_seed(1)
    d, h, T = 16, 4, 6
    mine = MultiHeadSelfAttention(d, h).double()
    ref = torch.nn.MultiheadAttention(d, h, batch_first=True).double()
    with torch.no_grad():
        ref.in_proj_weight.copy_(mine.qkv.weight); ref.in_proj_bias.copy_(mine.qkv.bias)
        ref.out_proj.weight.copy_(mine.out.weight); ref.out_proj.bias.copy_(mine.out.bias)
    x = torch.randn(3, T, d, dtype=torch.double)
    bad = ~causal_mask(T)                  # nn.MHA da True = taqiqlangan
    out_ref, _ = ref(x, x, x, attn_mask=bad, need_weights=False)
    assert torch.allclose(mine(x, causal_mask(T)), out_ref, atol=1e-10)


def test_sababiylik_kelajak_tokenlar_oldingi_chiqishga_taqsir_qilmaydi():
    torch.manual_seed(2)
    m = MiniTransformer(d=32, h=4, n_layers=2, max_len=20).eval()
    a = torch.randint(0, 10, (4, 12))
    b = a.clone(); b[:, 7:] = torch.randint(0, 10, (4, 5))   # 7-pozitsiyadan keyin o'zgartiramiz
    with torch.no_grad():
        la, lb = m(a), m(b)
    assert torch.allclose(la[:, :7], lb[:, :7], atol=1e-6)
    assert not torch.allclose(la[:, 8:], lb[:, 8:], atol=1e-3)


def test_oqitish_yoqotish_kamayadi_va_aniqlik_yuqori():
    m, hist = train(pos="sin", L=4, steps=500, bs=128, seed=0)
    assert hist[-1][1] < 0.3 * hist[0][1]
    em, ta = evaluate(m, 4, n=500)
    assert ta > 0.9 and em > 0.7, (em, ta)


def test_pozitsiyasiz_model_teskari_aylantirolmaydi():
    m, _ = train(pos="none", L=8, steps=600, bs=128, seed=0)
    em, ta = evaluate(m, 8, n=500)
    assert em < 0.1      # pozitsiya ma'lumoti yo'q -> to'liq mos kelish juda past
