# 2026-12-12 — Logistik regressiya va klassifikatsiya metrikalari

Tanlov asosi: 12-09 da chiziqli regressiya, 12-11 da bias-variance o'tildi. Klassik ML yo'nalishida
tabiiy keyingi qadam — klassifikatsiya: logistik regressiya va uni baholaydigan metrikalar (precision/recall/F1/ROC-AUC).

## Bugun nima qilindi
Logistik regressiyani NumPy'da noldan yozdik: sigmoid, binary cross-entropy, gradient tushish (GD) va Nyuton (IRLS) usuli,
L2 regulyarizatsiya. Confusion matrix, precision, recall, F1, ROC egri chizig'i va AUC'ni ham qo'lda yozdik.
`breast_cancer` (569 namuna, 30 belgi) da scikit-learn bilan solishtirdik, so'ng 2% musbat sinfli sintetik ma'lumotda accuracy tuzog'ini ko'rsatdik.

## Natijalar
Test to'plami (171 namuna), L2 lam=0.01:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| GD (noldan, 2000 iter) | 0.9825 | 0.9815 | 0.9907 | 0.9860 | 0.9969 |
| Nyuton (noldan, 15 iter) | 0.9825 | 0.9815 | 0.9907 | 0.9860 | 0.9969 |
| scikit-learn | 0.9825 | 0.9815 | 0.9907 | 0.9860 | 0.9969 |

- Og'irliklar farqi: max|w_GD − w_sk| = 3.2e-6, max|w_Nyuton − w_sk| = 2.7e-7.
- Nomutanosib ma'lumot (2% musbat): "har doim 0" accuracy=0.980, lekin recall=0; model t=0.5: acc=0.981, recall=0.056, F1=0.105;
  t=0.1: acc=0.974, recall=0.50, F1=0.439; ROC-AUC=0.787.
- Barcha 7 test o'tdi; o'qitish ~0.1 s.

Halol izoh: nomutanosib tajribada model zaif (AUC 0.79) — ma'lumot sintetik va musbat namunalar atigi ~18 ta, shuning uchun
raqamlar shovqinli. Maqsad aynan shuni ko'rsatish: accuracy yagona metrika bo'lsa, foydasiz model "yaxshi" ko'rinadi.
sklearn'da `C` parametri kelajakda `alpha` bilan almashtirilishi haqida ogohlantirish chiqdi (natijaga ta'sir qilmaydi).

## Nima uchun bu muhim
Firibgarlik aniqlash, tibbiy tashxis, spam filtri kabi real vazifalarda sinflar nomutanosib bo'ladi va xatolarning narxi turlicha;
to'g'ri metrika va chegara tanlash model tanlashdan ko'ra muhimroq bo'lishi mumkin. Logistik regressiya — kuchli baza model (baseline)
va neyron tarmoqning oxirgi qatlami (sigmoid + BCE) ham aynan shu.

## Asosiy tushunchalar
- Sigmoid va log-odds; binary cross-entropy (maksimal ehtimollik)
- Gradient: Xᵀ(p − y)/n — chiziqli regressiyadagi bilan deyarli bir xil shakl
- Nyuton usuli (Hessian) va uning tezligi
- Confusion matrix, precision, recall, F1, ROC-AUC (AUC = P(musbat bali > manfiy bali))
- Chegara (threshold) tanlovi; accuracy tuzog'i; train statistikasi bilan standartlash

## Ertaga
Yo'nalish 2 (Deep Learning): optimizatorlar — SGD, momentum va Adam'ni NumPy'da noldan yozish va MLP'da solishtirish.
