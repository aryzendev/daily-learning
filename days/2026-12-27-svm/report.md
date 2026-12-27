# 2026-12-27 — Tayanch vektorlar mashinasi (SVM) noldan

## Bugun nima qilindi
Navbat Klassik ML'da edi (1→2→3→1). Naive Bayes, daraxtlar, boosting o'tilgan, SVM esa hali yo'q; u 12-23 dagi axborot nazariyasi va 12-17 dagi MLE/MAP (regulyarizatsiya) bilan ham bog'liq, shuning uchun SVM tanlandi. NumPy'da dual masalani SMO usuli (ikkinchi tartibli ishchi juft tanlash bilan) yechadigan, chiziqli va RBF yadroli `SVC` yozildi. Alohida, primal masalani (hinge yo'qotish + L2) subgradient tushish bilan yechdik va ikkala yo'l bir optimumga kelishini ko'rsatdik. Natijalar scikit-learn `SVC` bilan solishtirildi.

## Natijalar
| Tajriba | Noldan | scikit-learn |
|---|---|---|
| Chiziqli (blobs), test aniqligi | 0.883 | 0.883 |
| Chiziqli: w | [0.9552, 1.0090], b=-0.00342 | [0.9552, 1.0089], b=-0.00343 |
| Chiziqli: tayanch vektorlar | 36 | 36 |
| Primal maqsad: SMO yechimi / subgradient | 33.5094 / 33.5099 | — |
| Moons RBF (C=1, γ=1), test aniqligi | 0.956 | 0.956 |
| Moons: bashoratlar mosligi; max |decision farqi| | 100%; 8.4e-5 | — |
| Moons: tayanch vektorlar | 64 | 64 |
| Digits 3 vs 8 (RBF, C=10), test aniqligi | 1.000 | 1.000 |

C va γ ta'siri (moons): C=0.1 → test 0.889 (127 SV, underfit); C=1 → 0.956; C=100,γ=50 → train 1.00, test 0.944 (156 SV, overfit). SMO 70–105 iteratsiyada yaqinlashdi, barcha tajribalar soniyadan qisqa.

Halol izoh: digits'dagi 3 vs 8 juftligi oson, 100% aniqlik modelni ajratib bermaydi — asosiy dalil sklearn bilan bir xil dual qiymat va tayanch vektorlar to'plami (testda tekshirilgan). Bashorat 1e-3 aniqlikda mos, aynan bir xil emas, chunki to'xtash sharti (tol=1e-4) yaqinlashtirish.

## Nima uchun bu muhim
SVM kichik va o'rta jadvalli/matnli ma'lumotlarda hamon kuchli baseline; marjin, yadro hiyla va dualilik g'oyalari regulyarizatsiya, kernel usullar va Gauss jarayonlarini tushunishga kerak. Hinge loss va L2 — zamonaviy chuqur o'rganishdagi yo'qotish va weight decay'ning bevosita qarindoshi.

## Asosiy tushunchalar
- Marjin (margin) va tayanch vektorlar (support vectors)
- Yumshoq marjin, C parametri; hinge yo'qotish
- Primal va dual masala, KKT shartlari, kuchli dualilik
- Yadro hiylasi (kernel trick), RBF yadro, γ
- SMO: ikkita alpha'ni birdan yangilash (Σαy=0 saqlansin)

## Ertaga
Yo'nalish 2 (Deep Learning): kichik Transformer bloki (attention + LayerNorm + MLP) yoki autoencoder.
