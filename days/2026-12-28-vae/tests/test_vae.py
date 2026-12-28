import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import torch
from torch.distributions import Normal, kl_divergence
from vae import VAE, AE, kl_gauss, neg_elbo, train_vae, load_data, recon_error


def test_shakllar():
    m = VAE(d_z=3); x = torch.rand(5, 64)
    logits, mu, lv = m(x)
    assert logits.shape == (5, 64) and mu.shape == (5, 3) and lv.shape == (5, 3)
    s = m.sample(7)
    assert s.shape == (7, 64) and (s >= 0).all() and (s <= 1).all()
    assert AE(d_z=2)(x)[0].shape == (5, 64)


def test_kl_yopiq_formula_torch_distributions_bilan_mos():
    g = torch.Generator().manual_seed(0)
    mu = torch.randn(6, 4, generator=g).double(); lv = torch.randn(6, 4, generator=g).double()
    ref = kl_divergence(Normal(mu, (0.5 * lv).exp()), Normal(torch.zeros_like(mu), torch.ones_like(mu))).sum(1)
    assert torch.allclose(kl_gauss(mu, lv), ref, atol=1e-12)
    assert kl_gauss(torch.zeros(1, 3), torch.zeros(1, 3)).item() == 0.0   # q = prior -> KL = 0


def test_reparametrizatsiya_gradient_va_taqsimot():
    mu = torch.tensor([[1.0, -2.0]], requires_grad=True); lv = torch.tensor([[0.0, 1.0]], requires_grad=True)
    eps = torch.tensor([[0.5, -1.0]])
    z = VAE.reparameterize(mu, lv, eps); z.sum().backward()
    assert torch.allclose(z, mu.detach() + (0.5 * lv.detach()).exp() * eps)
    assert torch.allclose(mu.grad, torch.ones(1, 2))                       # dz/dmu = 1
    assert torch.allclose(lv.grad, 0.5 * (0.5 * lv.detach()).exp() * eps)  # dz/dlogvar = 0.5*sigma*eps
    torch.manual_seed(0)
    zs = VAE.reparameterize(torch.full((200000, 1), 3.0), torch.full((200000, 1), np.log(4.0)))
    assert abs(zs.mean().item() - 3.0) < 0.02 and abs(zs.std().item() - 2.0) < 0.02


def test_elbo_kamayadi_va_rekonstruksiya_yaxshi():
    Xtr, Xte, _, _ = load_data(0)
    m, h = train_vae(Xtr, d_z=2, beta=1.0, epochs=40, seed=0)
    assert h[-1, 0] < 0.8 * h[0, 0]
    assert recon_error(m, Xte, True) < 0.06       # o'rtacha piksel MSE (tasodifiy bo'lsa ~0.1+)
    assert recon_error(m, Xte, True) < np.var(Xte, axis=0).mean() * 1.0   # o'rtacha-tasvir bazasidan yaxshi


def test_beta0_kl_katta_beta_katta_kl_kichik():
    Xtr, _, _, _ = load_data(0)
    _, h0 = train_vae(Xtr, d_z=4, beta=0.0, epochs=25, seed=0)
    _, h1 = train_vae(Xtr, d_z=4, beta=1.0, epochs=25, seed=0)
    assert h0[-1, 2] > 5 * h1[-1, 2]
