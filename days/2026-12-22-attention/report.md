# 2026-12-22 — Attention: scaled dot-product va multi-head self-attention (noldan)

**Tanlov asosi.** Navbat 2-yo'nalishda (Deep Learning). MLP, optimizatorlar, dropout/BN va CNN o'tilgan; keyingi mantiqiy qadam — Transformer'ning yuragi bo'lgan attention. U ham backprop (zanjir qoidasi, softmax Yakobiani), ham matritsa shakllari bilan ishlashni mustahkamlaydi.

## Bugun nima qilindi
Scaled dot-product attention va multi-head self-attention'ni NumPy'da forward va backward bilan qo'lda yozdim (autograd'siz), gradientlarni PyTorch autograd bilan tekshirdim. Keyin "kalit-qiymat eslab qolish" (associative recall) sintetik vazifasida attention modelini tartibsiz "bag-of-embeddings" baseline bilan solishtirdim. Diqqat xaritalari modelning haqiqatan to'g'ri tokenga qarashini ko'rsatdi.

## Natijalar
| Tekshiruv | Natija |
|---|---|
| NumPy SDPA ↔ `F.scaled_dot_product_attention` (maskali/maskasiz) | farq < 1e-10 |
| NumPy MHA backward ↔ torch autograd (dX, dWq, dWk, dWv, dWo) | farq < 1e-9 |
| Attention modeli, test aniqligi (tasodifiy = 12.5%) | **100.0%** (loss ≈ 0) |
| Bag-of-embeddings baseline, test aniqligi | **35.3%** (loss 1.339) |
| Diqqat argmax to'g'ri kalit pozitsiyasida | 100% (4000 test misoli) |
| $\sqrt{d_k}$ ga bo'lmaslik: $d_k=256$ da o'rtacha max(A) | 0.937 (bo'lganda 0.359) |
| Testlar | 6/6 o'tdi; o'qitish ~16 soniya (CPU) |

Eslatma (halollik): vazifa ataylab oson (6 juftlik, 1 qatlam), shuning uchun 100% — bu attention'ning tabiiy afzalligini ko'rsatadi, real NLP sifatini emas. Baseline'ning kuchsizligi esa tartibsizlikdan (juftlikni bog'lay olmaydi), parametr yetishmasligidan emas.

## Nima uchun bu muhim
Attention — Transformer, BERT, GPT va zamonaviy LLM'larning asosi. Backward'ni tushunish xotira/tezlik (FlashAttention) va maska xatolarini topishda kerak; $\sqrt{d_k}$ va softmax to'yinishi esa o'qitish barqarorligi masalasi.

## Asosiy tushunchalar
- So'rov (query), kalit (key), qiymat (value): Q·Kᵀ — o'xshashlik, softmax — vaznlar, V ning vaznli o'rtachasi — chiqish.
- $1/\sqrt{d_k}$: ball dispersiyasi $d_k$ ga proporsional, bo'lmasa softmax to'yinadi va gradient yo'qoladi.
- Softmax Yakobiani: $dS = A\odot(dA - \sum dA\odot A)$.
- Causal maska — kelajakni yopish (decoder); maskasiz — encoder.
- Pozitsiyasiz self-attention permutatsiya-ekvivariant: shuning uchun pozitsiya kodlash kerak.
- Multi-head: bir nechta kichik fazoda parallel attention, so'ng $W^O$ bilan birlashtirish.

## Ertaga
Navbat 3-yo'nalishda (amaliy loyiha / matematik asos): masalan, end-to-end kichik loyiha yoki ehtimollik/axborot nazariyasi (entropiya, KL-divergensiya).
