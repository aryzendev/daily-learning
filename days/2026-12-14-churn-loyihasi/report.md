# 2026-12-14 — Amaliy loyiha: mijoz ketishi (churn) bashorati

**Tanlov asosi:** navbat 3-yo'nalishda edi. Oldingi kunlarda algoritmlar (logistik regressiya, metrikalar, optimizatorlar) va bias-variance o'tildi; endi ularni birlashtirib, real loyiha tartibini (tozalash → pipeline → CV → baholash) mashq qilish mantiqiy.

## Bugun nima qilindi
3000 qatorli sintetik mijozlar ma'lumoti yaratildi (NaN, outlier, kategorik ustun, takroriy qator, nomutanosib sinf ~34% churn). Barcha preprocessing sklearn `Pipeline` ichida (imputatsiya → winsorizing → masshtablash → one-hot), shunda leakage bo'lmaydi. Uchta model 5-fold CV bilan solishtirildi, chegara validatsiyada tanlandi, test to'plami faqat oxirida bir marta ishlatildi.

## Natijalar
- Tozalash: 3040 → 2988 qator (52 takror olib tashlandi).
- CV ROC-AUC: Dummy 0.500, **LogReg 0.817 ± 0.012**, RandomForest 0.788, GradBoost 0.798.
- Test: ROC-AUC 0.819, PR-AUC 0.675, precision 0.603, recall 0.693, F1 0.645 (chegara 0.57).
- Leakage tajribasi: butun ma'lumotda fit qilingan preprocessor test AUC'ni 0.8198 ga chiqardi (to'g'ri: 0.8187) — bu yerda ta'sir ~0.001, deyarli sezilmaydi.
- Permutation importance: tenure (0.121), contract (0.116), support_calls (0.059), internet (0.047), monthly_charges (≈0).

## Halol izohlar (kutilmagan yoki yaxshi chiqmagan joylar)
- **LogReg g'olib bo'ldi**, chunki ma'lumot aynan logistik qoidadan generatsiya qilingan. Real ma'lumotda daraxt modellari yutishi mumkin — bu natijani umumlashtirmang.
- **Validatsiyada tanlangan chegara (0.57) testda F1'ni yaxshilamadi**: 0.645 vs standart 0.5 chegarada 0.667. Validatsiya to'plami kichik (~600 qator), F1 chegaraga shovqinli bog'liq. Chegarani CV bo'yicha tanlash barqarorroq bo'lardi.
- **Leakage ta'siri kichik** (oddiy median/masshtablash, katta tanlama). Tamoyil baribir muhim: kichik ma'lumot yoki target-encoding kabi murakkab qadamlarda ta'siri katta bo'ladi.
- **Kalibratsiya** grafigi modelni ortiqcha ishonchli ko'rsatdi (bashorat 0.9 → haqiqiy ~0.78): sababi `class_weight="balanced"` ehtimollarni siljitadi.
- monthly_charges importance ≈ 0: u internet turi bilan kuchli bog'liq va yashirin qoidada ta'siri kichik.

## Nima uchun bu muhim
Ishda modelning o'zidan ko'ra ma'lumot tayyorlash, to'g'ri bo'lish (split/leakage) va baholash intizomi ko'proq xato beradi. Bu pipeline shabloni har qanday jadval (tabular) loyihasiga ko'chadi.

## Asosiy tushunchalar
- Train / validation / test rollari; test'ga faqat bir marta tegish.
- `Pipeline` + `ColumnTransformer` — leakage'dan himoya.
- Kross-validatsiya, Dummy baseline.
- Chegara tanlash, PR-AUC, kalibratsiya, permutation importance.

## Ertaga
Yo'nalish 1: Klassik ML — qaror daraxti (decision tree) NumPy'da noldan (Gini/entropiya, bo'linish), sklearn bilan solishtirish.
