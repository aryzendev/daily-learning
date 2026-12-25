# 2026-12-25 — LSTM va RNN: vaqt bo'yicha backpropagation (BPTT) NumPy'da noldan

Tanlov: Deep Learning navbati; attention (12-22) va optimizatorlar (12-13) o'tilgan, lekin ketma-ketlik modellarining "asl" muammosi — uzoq masofali xotira va yo'qolayotgan gradient — hali ko'rilmagan. LSTM attention'ning tarixiy ota-onasi, shuning uchun bugun shuni noldan yozdik.

## Bugun nima qilindi
NumPy'da oddiy RNN va LSTM (forward + BPTT backward) noldan yozildi va PyTorch `nn.LSTM`/`nn.RNN` bilan forward hamda barcha gradientlar (dX, Wx, Wh, b) bo'yicha 1e-9 aniqlikda solishtirildi. "Birinchi tokenni T qadamdan keyin eslab qol" vazifasida (qolgan T-1 token — shovqin) RNN va LSTM o'qitildi. Gradient oqimi (‖dL/dh_t‖) va unutish darvozasi bias'ining ta'siri tajribada o'lchandi.

## Natijalar
- Noldan yozilgan LSTM/RNN vs PyTorch: forward va gradientlar farqi < 1e-9 (6 ta test o'tdi).
- Gradient oqimi (t=0 dagi norma / t=T-1 dagi norma, T=40, o'qitilmagan): RNN 7.4e-10; LSTM (forget bias=1) 2.1e-4; LSTM (forget bias=3) 0.32.
- Validatsiya aniqligi (2 seed, 800 qadam Adam lr=0.01; tasodifiy taxmin = 0.25):

| T | RNN | LSTM (forget bias=3) |
|---|-----|------|
| 10 | 1.00, 1.00 | 1.00, 1.00 |
| 25 | 0.235, 1.00 | 1.00, 1.00 |
| 40 | 0.995, 0.25 | 1.00, 1.00 |

- Ablyatsiya (T=25, 1 seed): forget bias 0 → 0.261, 1 → 0.245, 3 → 1.000.
- Jami tajriba vaqti ~154 soniya (CPU).

## Halol izoh
- RNN "umuman o'rganolmaydi" emas: T=25 va T=40 da bittadan seed'da u uzoq plato'dan keyin (~200 va ~750-qadamda) chiqib ketdi. Farq — ishonchlilikda: LSTM 6/6, RNN 4/6 (seed'lar kam, bu statistik isbot emas).
- Bu yerda LSTM faqat standart forget bias=1 bilan emas, bias=3 bilan ishladi: bias=1 da T=25 da o'rganmadi (0.245). Ya'ni "LSTM avtomatik yaxshi" emas — initsializatsiya muhim. Dastlabki urinishda (bias=1) LSTM RNN'dan yomon chiqqan edi.
- Vazifa sun'iy va juda sodda; real ma'lumotda xulosa boshqacha bo'lishi mumkin.

## Nima uchun bu muhim
Matn, vaqt qatorlari, sensor va audio ma'lumotlarida modelga uzoq kontekst kerak. LSTM'ni va gradient oqimini tushunish nima uchun Transformer/attention (har qadamga to'g'ridan-to'g'ri yo'l) va residual ulanishlar kerakligini tushuntiradi. Gradient kesish (clipping) va initsializatsiya real loyihalarda kundalik amaliyot.

## Asosiy tushunchalar
- Vaqt bo'yicha backpropagation (BPTT): ochilgan (unrolled) hisob grafigi bo'yicha zanjir qoidasi.
- Yo'qolayotgan gradient (vanishing gradient): RNN'da har qadam Wh va tanh' ga ko'paytiradi.
- Hujayra holati (cell state) c_t va additiv yangilanish: ∂c_t/∂c_{t-1} = f_t.
- Darvozalar (gates): kirish, unutish, chiqish; unutish bias'i (forget bias) initsializatsiyasi.
- Gradient kesish (gradient clipping).

## Ertaga
Amaliy loyiha yoki matematik asos (3-yo'nalish): masalan, end-to-end loyiha yoki ehtimollik/Bayes tasniflash chegarasi va kalibrlash (calibration).
