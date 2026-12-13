# 2026-12-13 — Optimizatorlar: SGD, Momentum, Nesterov, RMSProp, Adam

**Tanlov asosi:** navbat 2-yo'nalishda (Deep Learning) edi. 12-dekabrda MLP va backpropagation noldan yozilgan, shuning uchun mantiqiy keyingi qadam — gradientdan keyin parametrni *qanday* yangilash: optimizatorlar.

## Bugun nima qilindi
Beshta optimizator (SGD, Momentum, Nesterov, RMSProp, Adam) NumPy'da noldan yozildi va `torch.optim` bilan 50 qadam davomida solishtirildi — hammasi 1e-6 aniqlikda mos keldi. Keyin ular (1) egri vodiyli 2D funksiyada va (2) sklearn `digits` ustidagi 64-32-10 MLP'da (qo'lda yozilgan backward, sonli gradient bilan tekshirilgan) sinab ko'rildi. Yana o'qish tezligiga (learning rate) sezgirlik tajribasi o'tkazildi.

## Natijalar
| Optimizator | 30 epoxadan so'ng train loss | Test aniqligi |
|---|---|---|
| SGD (lr=0.1) | 0.0381 | 0.9644 |
| Momentum (lr=0.05, μ=0.9) | 0.0049 | 0.9622 |
| Nesterov (lr=0.05) | 0.0048 | 0.9644 |
| RMSProp (lr=0.003) | 0.0030 | 0.9689 |
| Adam (lr=0.003) | 0.0152 | 0.9689 |

- Noldan yozilgan versiya va `torch.optim`: 5 ta optimizatorning hammasida `rtol=1e-6` ichida bir xil (testlar o'tdi).
- 2D vodiyda (300 qadam) oxirgi f: SGD 0.048, RMSProp 0.0004, Momentum/Nesterov/Adam ≈ 0.
- LR sezgirligi (15 epoxa): lr=1e-3 da SGD 0.27 aniqlik, Adam 0.93; lr=3e-1 da SGD 0.96, Adam 0.96 (Adam 1e-1 da 0.94).
- Testlar: 11 ta, hammasi o'tdi. Umumiy ishga tushirish vaqti ~2 soniya.

**Halol izoh:** test aniqliklari orasidagi farq (0.962–0.969) test to'plamida (450 namuna) bir-ikki namunaga teng, ya'ni statistik jihatdan sezilarli emas; bitta seed bilan "kim yaxshi" degan xulosa chiqarib bo'lmaydi. Ishonchli farq — yaqinlashish tezligida va LR sezgirligida ko'rinadi. Har optimizator uchun lr qo'lda tanlandi (sozlash tizimli emas).

## Nima uchun bu muhim
Har bir neyron tarmoq o'qitishida optimizator va lr tanlovi natijani belgilaydi. Adam'ning nega "sukut bo'yicha yaxshi" ekanini va SGD+momentum nima uchun hamon katta modellarda ishlatilishini tushunish — o'qitish ishlamay qolganda diagnostika qilishning asosi.

## Asosiy tushunchalar
- Gradient tushish (gradient descent) va mini-batch (mini-batch) SGD
- Impuls (momentum) — o'tgan gradientlarning eksponensial o'rtachasi; Nesterov — "oldinga qarash"
- Moslashuvchan qadam (adaptive learning rate): RMSProp, Adam
- Bias-tuzatish (bias correction) Adam'da
- Noto'g'ri shartlangan (ill-conditioned) landshaft

## Ertaga
3-yo'nalish (amaliy loyiha yoki matematik asos): masalan, end-to-end kichik loyiha yoki ehtimollik/MLE va yo'qotish funksiyalari bog'liqligi.
