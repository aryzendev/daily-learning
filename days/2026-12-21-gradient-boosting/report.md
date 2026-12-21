# 2026-12-21 — Gradient Boosting (noldan)

**Tanlov sababi:** 15-dekabrda daraxt va random forest (bagging — variance kamaytiradi) o'tilgan. Boosting — ansamblning ikkinchi katta oilasi: daraxtlar ketma-ket quriladi va bias'ni kamaytiradi. 13-dekabrdagi gradient tushish g'oyasi bu yerda funksiyalar fazosida qo'llanadi.

## Bugun nima qilindi
NumPy'da kichik regressiya daraxti (kumulyativ yig'indilar bilan vektorlashtirilgan bo'linish qidiruvi), undan gradient boosting regressori (MSE, qoldiqqa daraxt o'qitish) va ikkilik klassifikatori (log-loss, manfiy gradient `y-p`, barglarda Nyuton qadami) yozildi. `make_friedman1` va `breast_cancer` da scikit-learn bilan solishtirildi; learning rate va daraxt chuqurligi ta'siri o'rganildi. 7 ta test o'tdi.

## Natijalar
| Tajriba | Noldan | scikit-learn |
|---|---|---|
| Friedman1, test RMSE (100 daraxt, lr=0.1, depth=3) | 1.5627 | 1.5642 |
| Bashoratlar korrelyatsiyasi / o'rtacha \|farq\| | 0.99993 / 0.0163 | |
| Train MSE (0 → 100 daraxt) | 26.70 → 0.48 | |
| Breast cancer, test aniqligi | 0.9357 | 0.9474 |
| Breast cancer, ROC-AUC | 0.9861 | 0.9863 |
| P(y=1) o'rtacha \|farq\|; sinf bashorati mosligi | 0.0032; 98.8 % | |
| Train log-loss (0 → 100 daraxt) | 0.660 → 0.0009 | |

Learning rate (200 daraxt, depth=3): lr=1.0 → min test RMSE 2.43 (13-bosqichda), oxirida 2.60 (overfitting/beqarorlik); lr=0.3 → 1.55 (55-bosqich); lr=0.1 → 1.53; lr=0.03 → 1.65 (hali yaqinlashmagan). Chuqurlik (150 daraxt, lr=0.1): d=1 → 1.84, d=2 → 1.66, d=3 → 1.54, d=5 → 1.69.

**Halol izoh:** Klassifikatsiyada noldan 0.9357, sklearn 0.9474 — test to'plami 171 ta namuna, farq ≈ 2 ta namuna (sinf bashorati 98.8 % mos), ya'ni statistik ahamiyatsiz; farq tasodifiy teng-gain bo'linishlar va sklearn'ning `friedman_mse` mezoni (biz oddiy MSE ishlatdik) tufayli. Boshqa tomondan, train log-loss 0.0009 gacha tushdi — model train'ni deyarli yodlagan; test AUC yuqori bo'lgani uchun zarar ko'rinmadi, lekin erta to'xtatish yoki kichikroq lr foydali bo'lardi. lr=0.1 egri chizig'ining minimumi oxirgi bosqichga to'g'ri keldi — 200 daraxt yetarli bo'lmasligi mumkin. Tajribalar bitta train/test bo'linishda; kross-validatsiya qilinmadi.

## Nima uchun bu muhim
Jadvalli ma'lumotlarda gradient boosting (XGBoost, LightGBM, CatBoost) eng kuchli baseline'lardan biri. Hyperparametrlarni (lr × daraxtlar soni × chuqurlik) tushunish amalda sozlash vaqtini keskin qisqartiradi.

## Asosiy tushunchalar
- Boosting va bagging farqi (ketma-ket / parallel; bias / variance)
- Funksiya fazosidagi gradient tushish; psevdo-qoldiq = manfiy gradient
- Qisqarish (shrinkage, learning rate) va daraxtlar soni orasidagi kelishuv
- Log-loss uchun log-odds va Nyuton barg qiymati
- Zaif o'rganuvchi (weak learner), erta to'xtatish

## Ertaga
Yo'nalish 2 (Deep Learning): RNN/LSTM — ketma-ketliklar bilan ishlash (PyTorch'da, avval NumPy'da bir qadam).
