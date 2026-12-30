# 2026-12-30 — Lasso, Elastic Net va kross-validatsiya (koordinata tushishi noldan)

**Tanlov sababi:** navbat 1-yo'nalishda (Klassik ML). Regulyarizatsiya (L1/L2) va kross-validatsiya mavzulari hali alohida o'tilmagan edi; Ridge (12-09, 12-17) va MAP (12-17) ustiga qurib, endi L1 jazo, siyraklik (sparsity) va giperparametrni to'g'ri tanlashni o'rgatadi.

## Bugun nima qilindi
NumPy'da koordinata tushishi (coordinate descent) bilan Lasso va Elastic Net, yumshoq bo'sag'a (soft-thresholding), regulyarizatsiya yo'li (path, warm start), K-fold kross-validatsiya (standartlash har bo'lak ichida — leakage yo'q) va "1-SE qoidasi" yozildi. Sintetik siyrak ma'lumot (n=150, p=40, faqat 6 ta haqiqiy belgi, belgilar o'zaro korrelyatsiyali) va `load_diabetes` ustida sinaldi. Natijalar scikit-learn bilan solishtirildi.

## Natijalar
- Noldan yozilgan Lasso vs `sklearn.Lasso` (alpha=0.15): koeffitsientlar farqi **3.8e-10**, nolmas koeffitsientlar soni 25 = 25. Elastic Net (l1_ratio=0.5): farq 5.6e-10. l1_ratio=0 Ridge yopiq formulasi bilan 1e-6 dan yaxshi mos (test).
- Sintetik ma'lumot test MSE (shovqin dispersiyasi = 4.0, ya'ni eng yaxshi mumkin ≈ 4): **OLS 8.66**, Lasso(alpha_min) **4.82**, Lasso(1-SE) **3.84**.
- 6/6 haqiqiy belgi ikkala qoidada ham topildi, lekin soxta belgilar: alpha_min da **22**, 1-SE da **9** (belgilar korrelyatsiyali, shuning uchun Lasso to'liq tozalay olmadi — bu halol xulosa).
- Elastic Net: 5 ta deyarli bir xil belgi guruhida Lasso koeffitsientlari `[0, 1.71, 0, 2.87, 0.44]` (bittasini tanlab, qolganlarini tashlaydi), Elastic Net esa `[1.00, 1.01, 0.99, 1.03, 1.00]` (guruhni teng taqsimlaydi; haqiqiy qiymat 1).
- Diabetes (10 belgi): test MSE OLS 3097.1, Lasso(min) 3121.9 (8/10 belgi), Lasso(1-SE) 3157.5 (6/10 belgi). **Bu yerda Lasso OLS'dan yaxshi emas** — p kichik, n katta, regulyarizatsiyaga ehtiyoj kam; foyda faqat sodda modelda (6 belgi) o'xshash xato.
- Testlar: 7 ta, hammasi o'tdi (0.7 s). Butun `run.py` ~2 s.

## Nima uchun bu muhim
Real loyihalarda belgilar ko'p (genomika, matn, jadval ma'lumotlari), namunalar kam bo'ladi. Lasso avtomatik belgi tanlaydi, Elastic Net korrelyatsiyali belgilarda barqaror; CV esa alpha kabi giperparametrni test to'plamiga qarab "yelkalamasdan" tanlashning standart yo'li.

## Asosiy tushunchalar
- L1 jazo → koeffitsientlar aynan 0 bo'ladi (siyraklik); L2 → faqat kichrayadi.
- Soft-thresholding: S(z, g) = sign(z)·max(|z|−g, 0) — koordinata yangilanishining yopiq yechimi.
- alpha_max: undan katta alpha'da hamma koeffitsient 0.
- Warm start: yo'lda har alpha oldingi yechimdan boshlanadi — juda tez.
- KKT shartlari: nolmas koeffitsientda gradient = alpha·sign(w), nolda |gradient| ≤ alpha (testda tekshirilgan).
- CV: standartlashni faqat o'quv bo'lagida o'rgan; 1-SE qoidasi — eng oddiy model.

## Ertaga
2-yo'nalish (Deep Learning): masalan, kichik Transformer bloki (attention va LayerNorm ustiga) yoki transfer learning/embeddinglar.
