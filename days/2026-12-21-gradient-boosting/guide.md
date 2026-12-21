<div class="cover" markdown="1">

# Gradient Boosting — noldan

**Sana:** 2026-12-21 · **Daraja:** o'rta · **O'qish vaqti:** ~35 daqiqa

Klassik ML — daraxtli ansambllar, ikkinchi qism

</div>

## 1. Kirish
Jadvalli ma'lumotlar (mijoz, kredit, narx bashorati) uchun eng ko'p g'olib bo'ladigan model oilasi — **gradient boosting** (XGBoost, LightGBM shular asosida). Bitta qaror daraxti sust va beqaror; random forest daraxtlarni *parallel* qurib o'rtachalaydi. Boosting esa daraxtlarni *ketma-ket* quradi: har yangi daraxt oldingilar qilgan **xatolarni** tuzatadi.

## 2. Intuitsiya
Tasavvur qiling, uy narxini taxmin qilyapsiz. Birinchi taxmin — hamma uy uchun o'rtacha narx. Albatta xato bo'ladi. Endi kichik daraxt shu **xatolarni** bashorat qilishga o'rganadi ("markazdagi katta uylar o'rtachadan qimmat"). Taxminga daraxt javobining kichik bir bo'lagini qo'shamiz. Yangi xatolar qoladi — yana bir daraxt. Yuzlab marta takrorlasak, xato tobora kichrayadi.

"Kichik bo'lak" — **learning rate** (qisqarish, shrinkage): har daraxtga ishonchni cheklab, ko'p kichik qadam bilan ehtiyotkor harakat qilamiz.

## 3. Matematika
Model: `F_m(x) = F_{m-1}(x) + lr · h_m(x)`, bu yerda
- `F_m` — m-bosqichdagi model, `F_0` — boshlang'ich (regressiyada `mean(y)`),
- `h_m` — m-daraxt, `lr` — learning rate.

**G'oya:** yo'qotish `L(y, F)` ni `F` bo'yicha gradient tushish bilan kamaytiramiz. `h_m` ni **manfiy gradientga** o'qitamiz:

`r_i = - ∂L(y_i, F)/∂F  (F = F_{m-1}(x_i))`

- **MSE** `L = ½(y−F)²` bo'lsa, `r = y − F` — oddiy qoldiq.
- **Log-loss** (ikkilik): `F` — log-odds, `p = σ(F) = 1/(1+e^{-F})`, `L = −[y·ln p + (1−y)·ln(1−p)]`. Manfiy gradient: `r = y − p`.

**Barg qiymati.** MSE'da barg = qoldiqlar o'rtachasi. Log-loss'da Nyuton qadami: `γ = Σ r_i / Σ p_i(1−p_i)`.

**Kichik misol.** `y = [1, 3, 5]`, `F_0 = 3`. Qoldiqlar: `[−2, 0, 2]`. Daraxt chap ikkita bo'lakni ajratsa va `lr = 0.5` bo'lsa, `F_1 = 3 + 0.5·[−1, −1, 2] = [2.5, 2.5, 4]` — xato kamaydi.

**Bo'linish mezoni.** Gradientlar `g` bo'yicha SSE kamayishi: `gain = S_L²/n_L + S_R²/n_R − S²/n`, `S` — gradientlar yig'indisi. Saralab, kumulyativ yig'indi bilan barcha chegaralarni bir o'tishda hisoblaymiz.

## 4. Bosqichma-bosqich kod
**1-qadam: eng yaxshi bo'linish** (`src/gboost.py`):
```python
order = np.argsort(X[:, j], kind="stable")
xs, gs = X[order, j], g[order]
cl = np.cumsum(gs)[:-1]            # chap guruh yig'indisi
nl = np.arange(1, n); nr = n - nl
gain = cl**2/nl + (total-cl)**2/nr - total**2/n
```
Faqat qo'shni qiymatlar *har xil* bo'lgan joylarda bo'lish mumkin (`xs[1:] > xs[:-1]`). Chegara — o'rtadagi nuqta.

**2-qadam: daraxt qurish** — rekursiya: `max_depth` ga yetsa yoki bo'linish yutuq bermasa, barg `sum(g)/sum(h)` qaytaradi (MSE uchun `h=1`).

**3-qadam: boosting tsikli (regressiya):**
```python
F = np.full(len(y), y.mean())
for _ in range(n_estimators):
    t = RegTree(max_depth).fit(X, y - F)   # qoldiqqa o'qitamiz
    F = F + lr * t.predict(X)
```
**4-qadam: klassifikatsiya** — `F` log-odds, har qadamda `p = sigmoid(F)`, daraxtga `r = y − p` va `h = p(1−p)` beramiz. Boshlang'ich `F_0 = ln(p̄/(1−p̄))`. Yakuniy ehtimol: `sigmoid(F)`.

## 5. Natijalar va grafiklar
![Bosqichlar](figures/bosqichlar_1d.png)

Sinus + shovqin: 1 ta daraxt — qo'pol zina; 10 ta — shakl ko'rinadi; 100 ta — silliq, lekin shovqinga ham moslasha boshlaydi.

![lr va chuqurlik](figures/lr_va_chuqurlik.png)

`lr=1.0` — tez tushadi, lekin keyin test xatosi *oshadi* (2.43 → 2.60). `lr=0.03` — 200 daraxtda hali yaqinlashmagan. `lr=0.1–0.3` — yaxshi kelishuv. Chuqurlik: `d=1` yetarli emas (1.84), `d=3` eng yaxshi (1.54), `d=5` oshib ketadi (1.69).

![Klassifikatsiya](figures/klassifikatsiya.png)

Chapda log-loss 0.66 → 0.0009 (train'ni yodlash!). O'ngda bizning va sklearn ehtimolliklari diagonalda — o'rtacha farq 0.003.

| | Noldan | sklearn |
|---|---|---|
| Friedman1 test RMSE | 1.5627 | 1.5642 |
| Breast cancer aniqlik | 0.9357 | 0.9474 |
| Breast cancer AUC | 0.9861 | 0.9863 |

Aniqlik farqi (171 ta test namunasida ≈ 2 ta) statistik ahamiyatsiz.

## 6. Ko'p uchraydigan xatolar
- **Juda katta learning rate** — xato tebranadi/oshadi (grafikda `lr=1.0`).
- **Daraxtlar sonini test bo'yicha tanlash** — optimistik baho; validatsiya yoki erta to'xtatish (early stopping) kerak.
- **Juda chuqur daraxtlar** — zaif o'rganuvchi o'rniga kuchli, overfitting.
- **Ma'lumot sizib chiqishi (data leakage)** — normallashtirish/kodlashni to'liq ma'lumotda qilish.
- Log-loss'da `p(1−p)` nolga yaqin bo'lsa barg qiymati portlaydi — maxrajga kichik son qo'shing.

## 7. Intervyu savollari
1. **Boosting va bagging farqi?** Bagging parallel, variance'ni kamaytiradi; boosting ketma-ket, bias'ni kamaytiradi.
2. **"Gradient" nima?** Yo'qotishning joriy bashoratlar bo'yicha hosilasi; daraxt manfiy gradientga o'qitiladi.
3. **Learning rate nega kichik?** Har daraxt ta'sirini cheklaydi, umumlashtirishni yaxshilaydi; lekin ko'proq daraxt kerak.
4. **MSE'da psevdo-qoldiq nima?** `y − F` — oddiy qoldiq.
5. **Overfittingga qarshi nima qilinadi?** Kichik lr, sayoz daraxt, erta to'xtatish, subsampling, regulyarizatsiya.

## 8. Mashqlar
1. (Oson) `GBRegressor`ga erta to'xtatish qo'shing: validatsiya xatosi 10 qadam yaxshilanmasa, to'xtang.
2. (O'rta) MSE o'rniga MAE uchun manfiy gradientni (`sign(y−F)`) chiqarib, regressorga `loss="mae"` qo'shing; chetki qiymatli ma'lumotda solishtiring.
3. (Qiyin) Subsampling (har daraxt uchun 50% tasodifiy qator — stochastic gradient boosting) va ko'p sinfli softmax variantini yozing.

## 9. Xulosa va manbalar
Gradient boosting = funksiyalar fazosida gradient tushish: boshlang'ich taxmin + kichik daraxtlar ketma-ketligi, har biri oldingi xatoni tuzatadi. Asosiy "tugmalar": learning rate, daraxtlar soni, chuqurlik.

Manbalar: J. Friedman, "Greedy Function Approximation: A Gradient Boosting Machine" (2001); scikit-learn hujjatlari, "Gradient Boosting" bo'limi; Hastie, Tibshirani, Friedman — *The Elements of Statistical Learning*, 10-bob.
