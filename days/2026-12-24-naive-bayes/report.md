# 2026-12-24 — Naive Bayes (Gauss, Multinomial, Bernoulli) noldan

**Tanlov sababi:** navbat 1-yo'nalishda (Klassik ML). Chiziqli/logistik regressiya, daraxtlar, k-means va boosting o'tilgan; ehtimoliy klassifikatorlar hali yo'q. Naive Bayes oldingi MLE/MAP va axborot nazariyasi darslariga to'g'ridan-to'g'ri tayanadi.

## Bugun nima qilindi
Naive Bayes'ning uch varianti NumPy'da noldan yozildi: `GaussianNB`, `MultinomialNB` (Laplas tekislash bilan), `BernoulliNB`. Hamma hisob logarifm fazosida va barqaror log-sum-exp bilan bajarildi. Natijalar scikit-learn bilan solishtirildi; qo'shimcha tajribalar: tekislash parametri alpha ta'siri, nol ehtimollik muammosi, underflow, kalibrlash.

## Natijalar
| Tajriba | Mening versiya | scikit-learn |
|---|---|---|
| GaussNB, ko'krak saratoni (test) | 0.9240 | 0.9240 |
| Ehtimollar farqi (maks.) | 2.0e-15 | — |
| MultinomialNB, digits | 0.8963 | 0.8963 |
| BernoulliNB, digits | 0.8611 | 0.8611 |
| GaussNB, digits (solishtirish) | 0.8481 | — |

- Multinomial va Bernoulli log-ehtimollari sklearn bilan 1e-8 dan yaxshi mos.
- alpha ta'siri digits'da juda kichik: 0.8944 (alpha≈0) → 0.9000 (alpha=10). Bu ma'lumotda nol sanoqlar kam, shuning uchun tekislash katta farq qilmaydi; matn kabi siyrak ma'lumotda ta'siri ancha katta (mini-korpusda alpha=0 da 15 ta −∞ qiymat va nan ball chiqdi).
- Underflow: 400 ta 1e-3 ko'paytmasi 0.0 beradi, logarifmlar yig'indisi −2763.1.
- Halol eslatma: Bernoulli birinchi urinishda 0.10 aniqlik berdi — sabab: ehtimollarni hisoblashda belgilarni ikkilikka o'tkazishni unutgan edim (xato topilib tuzatildi). Yakuniy kod testlardan o'tadi.
- Kalibrlash grafigi ko'rsatadiki, GaussNB ehtimollari ortiqcha ishonchli (0 va 1 ga yaqin), chunki belgilar mustaqil emas.

## Nima uchun bu muhim
Spam filtri, matn tasnifi va tez bazaviy model (baseline) sifatida ishlatiladi. Kam ma'lumot va ko'p belgi bo'lganda yaxshi ishlaydi, o'qitish bir o'tishda. Shuningdek, generativ va diskriminativ modellar farqini tushunish uchun asos.

## Asosiy tushunchalar
- Bayes teoremasi: P(c|x) ∝ P(c)·P(x|c)
- "Sodda" mustaqillik farazi: P(x|c)=Π P(x_j|c)
- Generativ va diskriminativ model farqi
- Laplas tekislash (Laplace smoothing) va nol ehtimollik
- Log-fazoda hisoblash, log-sum-exp
- Kalibrlash (calibration)

## Ertaga
2-yo'nalish (Deep Learning): masalan, LSTM/GRU yoki autoencoder.
