# 2027-01-01 — Nomutanosib sinflar: firibgarlikni aniqlash loyihasi

Tanlov asosi: 3-yo'nalish (amaliy loyiha) navbatda. Oldingi loyiha (churn, 12-14) da nomutanosiblik faqat qisqa tilga olingan edi; bugun uni chuqur o'rganamiz: metrikalar (12-12), MLE/MAP va kalibratsiya (12-17) va kross-validatsiya (12-30) ustiga quriladi.

## Bugun nima qilindi
60 000 ta sintetik tranzaksiyada (firibgarlik ulushi 1.23%, train'da 442 ta musbat) 6 ta model solishtirildi: oddiy LogReg, `class_weight="balanced"`, tasodifiy oversampling, SMOTE (noldan yozilgan), oddiy va balanslangan HistGradientBoosting. ROC-AUC, average precision (AP), PR egri chizig'i, xarajatga asoslangan chegara tanlash va kalibratsiya NumPy'da noldan yozildi, sklearn bilan farqi 0.0. Yana SMOTE'ni kross-validatsiyadan oldin qo'llash (sizish) va to'g'ri qo'llash solishtirildi.

## Natijalar
Test to'plami (15 000 qator, 184 firibgarlik). Xarajat = 1·FP + 50·FN.

| Model | ROC-AUC | AP | P/R @0.5 | Xarajat @0.5 | Xarajat (val'da tanlangan chegara) | Brier |
|---|---|---|---|---|---|---|
| LogReg | 0.898 | 0.304 | 0.72/0.09 | 6705 | 3274 | 0.0100 |
| LogReg balanced | 0.898 | 0.299 | 0.06/0.78 | 3551 | 3238 | 0.1132 |
| LogReg oversample | 0.898 | 0.298 | 0.06/0.78 | 3546 | 3227 | 0.1133 |
| LogReg SMOTE | 0.897 | 0.293 | 0.06/0.78 | 3482 | 3391 | 0.1094 |
| HistGB | 0.879 | 0.196 | 0.55/0.12 | 6465 | 3846 | 0.0109 |
| HistGB balanced | 0.887 | 0.194 | 0.06/0.73 | 3560 | 3355 | 0.0919 |

- "Hech narsa aniqlamaydigan" model: aniqlik 98.78%; modelsiz xarajat 7350. Oddiy LogReg aniqligi 98.84% — deyarli farqsiz, lekin recall atigi 0.09.
- Noldan yozilgan `roc_auc` va `average_precision` sklearn bilan farqi: 0.0 (teng skorlar bilan ham).
- Sizish: SMOTE'ni CV'dan oldin qo'llasak AP 0.312, to'g'ri (fold ichida) 0.198 — sizish natijani ~58% ga shishiradi (HistGB).
- Balans usullari o'rtacha bashoratni buzadi: o'rtacha ehtimol 0.235 (haqiqiy ulush 0.012), oddiy LogReg 0.0115.

## Nima uchun bu muhim
Firibgarlik, kasallik, nosozlik, churn — real vazifalarning ko'pida musbat sinf kam. Noto'g'ri metrika (accuracy) yoki noto'g'ri resampling (sizish) ishlatilsa, model "a'lo" ko'rinadi, lekin ishlab chiqarishda foydasiz bo'ladi.

## Asosiy tushunchalar
- Accuracy paradoksi; PR egri chizig'i va AP nomutanosiblikda ROC-AUC'dan informativroq.
- class_weight / oversampling / SMOTE saralash sifatini (AUC/AP) yaxshilamadi — ular asosan chegarani siljitadi va ehtimollarni buzadi (halol topilma: bu ma'lumotda ular oddiy model + to'g'ri chegaradan ustun emas: 3238 vs 3274, farq shovqin ichida).
- Chegara xarajatlar nisbatiga ko'ra validatsiyada tanlanadi (nazariy: t ≈ c_FP/(c_FP+c_FN) = 0.02 ga yaqin, topilgan 0.029).
- Resampling faqat train (yoki CV fold'ining train qismi) ichida.

## Cheklovlar (halollik)
Test'da atigi 184 musbat — xarajat farqlari (3238 vs 3274) statistik ahamiyatsiz. HistGB kam musbat bilan LogReg'dan yomon: haqiqiy qoida logistik, shuning uchun LogReg "uy maydonida".

## Ertaga
Yo'nalish 1 (Klassik ML): PCA yoki k-NN / ansambl usullarini (bagging, stacking) noldan.
