<div class="cover" markdown="1">

# Churn loyihasi: ma'lumotdan xulosagacha

**Sana:** 2026-12-14 · **Daraja:** boshlang'ichdan o'rtagacha · **O'qish vaqti:** ~35 daqiqa

Amaliy ML loyiha tartibi: tozalash → Pipeline → kross-validatsiya → baholash

</div>

## 1. Kirish

Telekom kompaniyasi qaysi mijoz ketishini (churn) oldindan bilmoqchi, shunda ularga chegirma taklif qila oladi. Real hayotda bunday jadval iflos bo'ladi: bo'sh kataklar, xato kiritilgan sonlar, takroriy qatorlar. Modelning o'zi ko'pincha 10% ish, qolgan 90% — to'g'ri tayyorlash va halol baholash.

Bugungi loyiha shu butun yo'lni kichik masshtabda bosib o'tadi.

## 2. Intuitsiya

Imtihonga tayyorlanishni o'ylang. Mashq savollari — **train**, o'zingizni sinab ko'rish uchun savollar — **validation**, haqiqiy imtihon — **test**. Agar imtihon savollarini oldindan ko'rib qo'ysangiz (ma'lumot sizib chiqishi, *data leakage*), ball yuqori chiqadi, lekin bu o'zingizni aldash.

Shuning uchun qoida: **har qanday "o'rganiladigan" qadam** (median hisoblash, masshtablash, model) faqat train ma'lumotidan o'rganadi, test'dan emas.

## 3. Matematika

Ishlatilgan asosiy formulalar:

- Median bilan to'ldirish: `x_nan → median(x_train)`
- Standartlashtirish: `z = (x − μ_train) / σ_train`
- Winsorizing: `x → clip(x, q01_train, q99_train)` (1% va 99% kvantillar)
- Logistik regressiya: `ŷ = σ(w·x + b)`, bu yerda `σ(t) = 1 / (1 + e^(−t))`
- Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2·P·R/(P+R)
- Chegara `t`: `sinf = 1`, agar `ŷ ≥ t`

Kichik misol: train'da `tenure` medianasi 30 bo'lsa, bo'sh `tenure` kataklari 30 ga almashadi — test'dagi bo'sh katak ham **train** medianasi (30) bilan to'ldiriladi, test medianasi bilan emas.

## 4. Bosqichma-bosqich kod

**1-qadam. Iflos ma'lumot** (`src/data.py`): yashirin logistik qoida bilan `churn` yaratiladi, so'ng NaN, outlier (×20) va 40 ta takror qo'shiladi.

```python
df = clean(make_churn_data(seed=0))   # takrorlar olib tashlanadi
```

**2-qadam. Split.** Avval test (20%) ajratiladi, qolgani train/val ga bo'linadi. `stratify=y` — sinf ulushi saqlanadi.

```python
X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
```

**3-qadam. Pipeline** (`src/pipeline.py`): sonli ustunlar uchun imputer → winsorizer → scaler; kategorik uchun imputer → one-hot.

```python
ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("win", Winsorizer()), ("sc", StandardScaler())]), NUM),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
```

`Winsorizer` o'z `fit` metodida kvantillarni **faqat berilgan (train) ma'lumotdan** hisoblaydi.

**4-qadam. Baseline va CV.** Dummy model (har doim sinf ulushini aytadi) AUC=0.5 beradi — har bir real model undan yaxshi bo'lishi shart.

```python
cross_val_score(make_pipeline(m), X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc")
```

Pipeline CV ichida har fold'da qayta fit bo'ladi, shuning uchun leakage yo'q.

**5-qadam. Chegara tanlash.** Validatsiya ehtimollarida F1 maksimal bo'lgan `t` qidiriladi (`best_threshold`).

**6-qadam. Yakuniy baho.** Train+val'da qayta o'qitish, test'da **bir marta** baholash.

**7-qadam. Talqin.** `permutation_importance` — ustun qiymatlarini aralashtirganda AUC qancha tushishini o'lchaydi.

## 5. Natijalar va grafiklar

| Model | CV ROC-AUC |
|---|---|
| Dummy | 0.500 |
| LogReg | 0.817 ± 0.012 |
| RandomForest | 0.788 ± 0.011 |
| GradBoost | 0.798 ± 0.014 |

Test (LogReg, chegara 0.57): ROC-AUC 0.819, PR-AUC 0.675, precision 0.603, recall 0.693, F1 0.645.

![EDA](figures/eda.png)

*Shartnoma turi churn'ga kuchli ta'sir qiladi; oylik to'lov grafigida o'ngda xato (×20) qiymatlar ko'rinadi; to'rt ustunda bo'sh kataklar bor.*

![CV](figures/cv_modellar.png)

*LogReg eng yuqori — chunki ma'lumot logistik qoidadan yaratilgan. Real ma'lumotda boshqacha bo'lishi mumkin.*

![Baholash](figures/baholash.png)

*Chap: ROC. O'rta: chalkashlik matritsasi (304 TN, 92 FP, 62 FN, 140 TP). O'ng: kalibratsiya — egri chiziq diagonaldan pastda, ya'ni model ortiqcha ishonchli (`class_weight="balanced"` ehtimollarni siljitadi).*

![Muhimlik](figures/muhimlik.png)

*Eng muhim: tenure va contract.*

**Halol eslatma:** validatsiyada tanlangan chegara (0.57) testda F1'ni yaxshilamadi (0.645 vs 0.667 chegara 0.5 da) — validatsiya kichik, F1 shovqinli. Leakage tajribasi ham deyarli farq bermadi (0.8198 vs 0.8187), chunki oddiy statistikalar va katta tanlama.

## 6. Ko'p uchraydigan xatolar

1. **Data leakage:** imputer/scaler'ni butun ma'lumotda fit qilish. Yechim: hammasi `Pipeline` ichida.
2. **Test'ni ko'p marta ishlatish:** har safar test'ga qarab model o'zgartirsangiz, test validatsiyaga aylanadi.
3. **Faqat accuracy'ga qarash:** 66% mijoz ketmasa, "hech kim ketmaydi" modeli 66% aniqlik beradi. PR-AUC/F1/recall'ga qarang.
4. **Baseline'siz xulosa:** Dummy bilan solishtirmasdan "0.8 yaxshi" deb bo'lmaydi.
5. **Ehtimollarni to'g'ridan-to'g'ri ishonish:** `class_weight` yoki boosting kalibratsiyani buzadi.
6. **Bitta split'ga ishonish:** kichik farqlar (0.79 vs 0.80) shovqin bo'lishi mumkin — std'ga qarang.

## 7. Intervyu savollari

1. **Data leakage nima, qanday oldini olasiz?** — Test (yoki kelajak) ma'lumoti train jarayoniga kirib qolishi. Split'ni birinchi qiling, barcha o'rganiladigan qadamlarni train'da fit qilib, Pipeline/CV ichida bajaring.
2. **Nomutanosib sinflarda qaysi metrikalar?** — Precision, recall, F1, PR-AUC; accuracy yoki faqat ROC-AUC chalg'itishi mumkin.
3. **Nega validation va test alohida?** — Validatsiya model/giperparametr/chegara tanlash uchun; test — yakuniy, bir martalik, noxolis baho.
4. **Median va o'rtacha bilan to'ldirish farqi?** — Median outlierga chidamli.
5. **Permutation importance'ning kamchiligi?** — Bog'liq (korrelyatsiyali) ustunlarda importance bo'linib ketadi yoki kamayadi (bizda monthly_charges ≈ 0).

## 8. Mashqlar

1. **(Oson)** `SimpleImputer` strategiyasini `mean` ga almashtirib, CV AUC o'zgarishini o'lchang.
2. **(O'rta)** `best_threshold` ni validatsiya o'rniga CV (`cross_val_predict`) ehtimollarida bajaring va testda F1 barqarorroq bo'ladimi tekshiring.
3. **(Qiyin)** `class_weight` siz LogReg o'qiting va kalibratsiya grafigini solishtiring; so'ng `CalibratedClassifierCV` bilan to'g'rilang. Keyin ataylab leakage'ni kuchaytiring (masalan, test'dagi target bilan encoding) va AUC qanchalik soxta oshishini ko'ring.

## 9. Xulosa va qo'shimcha manbalar

Asosiy g'oya: **to'g'ri jarayon > murakkab model**. Split → Pipeline → CV → bir martalik test → talqin.

Qo'shimcha: scikit-learn hujjatlari ("Common pitfalls and recommended practices", "Pipeline and ColumnTransformer", "Probability calibration", "Permutation feature importance").
