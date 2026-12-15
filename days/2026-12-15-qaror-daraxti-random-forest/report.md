# 2026-12-15 — Qaror daraxti va Random Forest (noldan)

**Tanlov sababi:** 12-dekabrda chiziqli model (logistik regressiya) va bias-variance (11-dekabr) o'tilgan. Daraxt — chiziqli bo'lmagan, past bias / yuqori variance model: bias-variance nazariyasini amalda ko'rsatadi, forest esa variance'ni kamaytirish yo'lini (bagging) ko'rsatadi.

## Bugun nima qilindi
NumPy'da Gini aralashmasi (impurity) bo'yicha qaror daraxtini (saralash + kumulyativ sanash orqali O(n log n) bo'linish qidiruvi bilan) va undan random forest (bootstrap, har bo'linishda tasodifiy belgilar, OOB bahosi, belgilar muhimligi) yozdik. `make_moons` da chuqurlik va overfitting, `breast_cancer` da scikit-learn bilan solishtirish o'tkazildi. 8 ta test o'tdi.

## Natijalar
| Tajriba | Noldan | scikit-learn |
|---|---|---|
| Breast cancer, daraxt (depth=4), test aniqligi | 0.930 | 0.924 |
| Ikkala daraxt bashoratlari mosligi | 99.4 % | |
| Breast cancer, forest (100), test aniqligi | 0.930 | 0.936 |
| Forest OOB aniqligi | 0.965 | 0.957 |
| Belgilar muhimligi korrelyatsiyasi | 0.935 | |

Moons (noise=0.3): cheksiz daraxt train=1.000, test=0.875 (overfitting); eng yaxshi chuqurlik=2 (test 0.917); forest(100) test=0.892, OOB=0.879. O'qitish vaqti: forest ~0.3 s.

**Halol izoh:** moons'da forest (0.892) eng yaxshi sayoz daraxtdan (0.917) past chiqdi. Test to'plami atigi 120 nuqta (1 nuqta ≈ 0.8 %), shuning uchun bu farq statistik ahamiyatli emas; bundan tashqari 0.917 — chuqurlikni test bo'yicha tanlash natijasi, ya'ni optimistik baho. Forest cheksiz daraxtdan (0.875) yaxshiroq va chegarasi silliqroq — bu kutilgan effekt. Shuningdek OOB egri chizig'i daraxtlar soni oshganda monoton emas (kichik tanlanma shovqini). Breast cancer'da forest va daraxt orasida farq kichik (0.930 vs 0.930 noldan).

## Nima uchun bu muhim
Jadvalli ma'lumotlarda daraxtli ansambllar (random forest, gradient boosting) hozirgacha kuchli baseline. OOB — alohida validatsiya to'plamisiz baholash usuli; belgilar muhimligi — modelni izohlashning birinchi qadami (lekin cheklovlari bor).

## Asosiy tushunchalar
- Gini aralashmasi (Gini impurity), axborot yutug'i (gain)
- Ochko'z (greedy) bo'linish, to'xtatish mezonlari (max_depth, min_samples_leaf)
- Overfitting va yodlash; bias-variance
- Bagging, bootstrap, out-of-bag (OOB) baho
- max_features (dekorrelyatsiya), belgilar muhimligi

## Ertaga
Yo'nalish 2 — Deep Learning: aktivatsiya funksiyalari, dropout va batch normalization (PyTorch).
