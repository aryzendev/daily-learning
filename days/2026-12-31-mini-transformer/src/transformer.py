"""Kichik decoder-only Transformer (PyTorch), qismlari qo'lda yozilgan.

Vazifa: raqamlar ketma-ketligini teskari aylantirish.
Kirish:  x1..xL SEP y1..yL  (y = x ning teskarisi)
Model keyingi tokenni bashorat qiladi (til modeli kabi), yo'qotish faqat y qismida.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 11          # 0..9 raqamlar + 10 = SEP
SEP = 10


def make_batch(n, L, gen):
    """n ta (x SEP reversed(x)) ketma-ketlik. Qaytaradi: tokenlar (n, 2L+1)."""
    x = torch.randint(0, 10, (n, L), generator=gen)
    sep = torch.full((n, 1), SEP)
    return torch.cat([x, sep, x.flip(1)], dim=1)


def sinusoidal_pe(T, d):
    """Sinus/kosinusli pozitsion kodlash (Vaswani va b., 2017)."""
    pos = torch.arange(T).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def causal_mask(T):
    """True = ruxsat etilgan (i-pozitsiya faqat j<=i ni ko'radi)."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool))


def attention(q, k, v, mask=None):
    """Scaled dot-product attention: softmax(QK^T/sqrt(dk)) V. Qaytaradi (chiqish, vaznlar)."""
    dk = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(dk)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    w = torch.softmax(scores, dim=-1)
    return w @ v, w


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        assert d % h == 0
        self.d, self.h = d, h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.last_w = None

    def forward(self, x, mask):
        B, T, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # (B,T,d) -> (B,h,T,d/h)
        sp = lambda t: t.view(B, T, self.h, d // self.h).transpose(1, 2)
        o, w = attention(sp(q), sp(k), sp(v), mask)
        self.last_w = w.detach()
        return self.out(o.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    """Pre-LN blok: x + MHA(LN(x)); x + MLP(LN(x))."""
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = MultiHeadSelfAttention(d, h)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, mask):
        x = x + self.att(self.ln1(x), mask)
        return x + self.mlp(self.ln2(x))


class MiniTransformer(nn.Module):
    def __init__(self, d=64, h=4, n_layers=2, max_len=64, pos="sin"):
        super().__init__()
        self.d, self.pos_kind, self.max_len = d, pos, max_len
        self.emb = nn.Embedding(VOCAB, d)
        if pos == "learned":
            self.pos = nn.Embedding(max_len, d)
        elif pos == "sin":
            self.register_buffer("pe", sinusoidal_pe(max_len, d))
        elif pos != "none":
            raise ValueError(pos)
        self.blocks = nn.ModuleList([Block(d, h) for _ in range(n_layers)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB)

    def forward(self, tok):
        B, T = tok.shape
        x = self.emb(tok) * math.sqrt(self.d)
        if self.pos_kind == "learned":
            x = x + self.pos(torch.arange(T))
        elif self.pos_kind == "sin":
            x = x + self.pe[:T]
        m = causal_mask(T)
        for b in self.blocks:
            x = b(x, m)
        return self.head(self.lnf(x))


def lm_loss(model, tok, L):
    """Keyingi-token kross-entropiyasi; faqat javob (y) qismi bo'yicha."""
    logits = model(tok[:, :-1])            # (B, 2L, V); i-pozitsiya tok[i+1] ni bashorat qiladi
    tgt = tok[:, 1:]
    lg, tg = logits[:, L:], tgt[:, L:]     # SEP dan keyingi bashoratlar
    return F.cross_entropy(lg.reshape(-1, VOCAB), tg.reshape(-1))


@torch.no_grad()
def greedy_generate(model, x, L):
    """x: (n, L) -> x SEP dan keyin L ta tokenni ochko'z (greedy) generatsiya qiladi."""
    model.eval()
    seq = torch.cat([x, torch.full((x.shape[0], 1), SEP)], dim=1)
    for _ in range(L):
        nxt = model(seq)[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], dim=1)
    return seq[:, L + 1:]


def train(pos="sin", L=8, steps=1500, bs=128, lr=2e-3, seed=0, d=64, h=4, n_layers=2, log_every=50):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1000)
    model = MiniTransformer(d, h, n_layers, max_len=2 * L + 1, pos=pos)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    hist = []
    for s in range(steps):
        model.train()
        loss = lm_loss(model, make_batch(bs, L, gen), L)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if s % log_every == 0 or s == steps - 1:
            hist.append((s, loss.item()))
    return model, hist


def evaluate(model, L, n=2000, seed=12345):
    """To'liq mos kelish (exact match) va token aniqligi — yangi tasodifiy ketma-ketliklarda."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 10, (n, L), generator=gen)
    pred = greedy_generate(model, x, L)
    ok = pred == x.flip(1)
    return ok.all(1).float().mean().item(), ok.float().mean().item()
