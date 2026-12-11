<div class="cover" markdown="1">

# Bias-variance dekompozitsiyasi

**Xato qayerdan keladi va uni qanday boshqarish mumkin**

Sana: 2026-12-11 · Daraja: boshlang'ich → o'rta · O'qish vaqti: ~45 daqiqa

Yo'nalish 3: matematik asos

</div>

## 1. Kirish

Tasavvur qiling: uy narxini bashorat qiladigan model quryapsiz. Juda sodda model (faqat maydon bo'yicha to'g'ri chiziq) har doim bir xil xato qiladi. Juda murakkab model (100 ta belgi, chuqur daraxt) o'quv ma'lumotini yodlab oladi, lekin yangi uylarda tasodifiy xato qiladi. Qaysi xatoni qanday tuzatish kerak? Bu qo'llanma shu savolga matematik javob beradi: xatoni **siljish (bias)**, **tarqoqlik (variance)** va **shovqin (noise)** ga ajratamiz va buni o'zimiz yozgan kod bilan o'lchaymiz.

## 2. Intuitsiya

Modelni "miltiq", ma'lumotni "o'q otish uchun mashq" deb tasavvur qiling. Har safar yangi o'quv to'plami olib modelni qayta o'qitamiz — bu yangi o'q.

- **Bias** — o'qlarning o'rtacha joyi nishondan qanchalik uzoq. Sodda model "egri miltiq": hech qachon sinusni to'g'ri chiziq bilan egib bera olmaydi.
- **Variance** — o'qlar bir-biridan qanchalik sochilgan. Murakkab model har bir tasodifiy shovqinga moslashadi, shuning uchun har gal boshqacha chiziq chiqadi.
- **Shovqin** — nishonning o'zi titrayapti (o'lchash xatosi). Uni hech qanday model kamaytira olmaydi.

## 3. Matematika

Haqiqat: `y = f(x) + ε`, bunda `ε` ning o'rtachasi 0, dispersiyasi `σ²`. O'quv to'plami `D` tasodifiy, shuning uchun model `f̂_D(x)` ham tasodifiy. Belgilar:

- `f(x)` — haqiqiy funksiya; `f̂(x)` — model bashorati;
- `E_D[·]` — turli o'quv to'plamlari bo'yicha o'rtacha.

Dekompozitsiya (x nuqtada):

```
E[(y − f̂(x))²] = ( E_D[f̂(x)] − f(x) )²  +  E_D[ (f̂(x) − E_D[f̂(x)])² ]  +  σ²
                 \_____ bias² ______/      \________ variance _________/   shovqin
```

Isboti qisqacha: `y − f̂` ni `(y − f) + (f − E f̂) + (E f̂ − f̂)` deb yozib kvadratga ko'taramiz; ko'paytma hadlarning matematik kutilmasi nolga teng, chunki `ε` va `D` mustaqil, va `E[E f̂ − f̂] = 0`.

Kichik misol: agar bir nuqtada bashoratlar 0.8, 1.0, 1.2 va haqiqat `f = 0.5` bo'lsa: o'rtacha 1.0, bias² = (1.0−0.5)² = 0.25; variance = ((−0.2)²+0+0.2²)/3 ≈ 0.027.

Ridge regressiya: `w = (XᵀX + λI')⁻¹ Xᵀ y`, bunda `I'` — birlik matritsa, lekin bias (kesishma) ustuni uchun nol. `λ` ortishi koeffitsientlarni kichraytiradi: variance ↓, bias ↑.

## 4. Bosqichma-bosqich kod

**1-qadam. Ma'lumot.** Haqiqat `sin(2πx)`, shovqin `σ=0.3`. x ni stratifikatsiyalangan olamiz (sababi 7-bo'limda).

```python
def namuna_ol(n, rng, sigma=0.3):
    x = (np.arange(n) + rng.uniform(0, 1, n)) / n
    y = np.sin(2*np.pi*x) + rng.normal(0, sigma, n)
    return x, y
```

**2-qadam. Bazis.** Legendre ko'phadlari — oddiy `1, x, x², …` bilan bir xil fazo, lekin son jihatdan barqaror.

```python
def vandermonde(x, daraja):
    z = 2*np.asarray(x) - 1
    return np.polynomial.legendre.legvander(z, daraja)
```

**3-qadam. Ridge.** `λ=0` bo'lsa `lstsq`, aks holda normal tenglama; bias ustuni jazolanmaydi.

```python
def ridge_fit(X, y, lam=0.0):
    if lam == 0.0:
        return np.linalg.lstsq(X, y, rcond=None)[0]
    I = np.eye(X.shape[1]); I[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + lam*I, X.T @ y)
```

**4-qadam. Tajriba.** R=300 marta yangi o'quv to'plami, har birida o'qitamiz, bashoratlarni `P` (R × test nuqtalari) matritsasiga yig'amiz.

```python
ortacha = P.mean(axis=0)
bias2    = np.mean((ortacha - f) ** 2)
variance = np.mean(P.var(axis=0))
```

**5-qadam. Tekshiruv.** `bias² + variance + σ²` ni mustaqil hisoblangan test MSE bilan solishtiramiz (test `test_dekompozitsiya_yigindisi_test_mse_ga_yaqin`).

## 5. Natijalar va grafiklar

![Modellarning o'qitilgan nusxalari](figures/spagetti.png)

Chapda: 1-daraja barcha nusxalarda deyarli bir xil (kichik variance), lekin sinusdan uzoq (katta bias). O'ngda: 12-daraja o'rtacha bo'yicha sinusga to'g'ri keladi (bias ≈ 0), lekin alohida nusxalar, ayniqsa chetlarda, vahshiyona tebranadi (variance 0.50).

![Daraja bo'yicha xato](figures/daraja_egri.png)

Daraja ortishi bilan bias² keskin tushadi (3-darajadan keyin ≈ 0), variance esa muttasil o'sadi. Test MSE minimumi 3-darajada (0.109), nazariy pastki chegara σ²=0.09 ga yaqin. Eslatma: 1 va 2-daraja bias'i bir xil — sinus bu oraliqda toq-simmetrik, juft had yordam bermaydi.

![Ridge λ ta'siri](figures/lambda_egri.png)

12-darajali model uchun λ ni oshirish variance'ni 0.41 dan 0.02 gacha tushiradi, test MSE 0.50 → 0.125. λ=10 da bias² ko'tariladi (0.19) — haddan tashqari regulyarizatsiya (underfit).

| Taqqoslash | Natija |
|---|---|
| Noldan Ridge va scikit-learn Ridge | max farq 7.8e-16 |
| bias²+var+σ² va test MSE | farq ≤ 0.003 |
| Testlar | 6/6 |

## 6. Ko'p uchraydigan xatolar

- **Bias va variance'ni bitta o'quv to'plamida "o'lchash".** Ular to'plamlar bo'yicha o'rtacha ta'riflanadi; bitta fit bilan faqat taxmin qilinadi (bootstrap kerak).
- **Test ma'lumotini tuning uchun ishlatish (data leakage).** λ yoki darajani test bo'yicha tanlash baholashni yaxshilab ko'rsatadi; kross-validatsiyadan foydalaning.
- **Normallashtirmasdan Ridge.** Belgilar shkalasi har xil bo'lsa, jazo adolatsiz tarqaladi; avval standartlashtiring (o'rtacha/std ni faqat o'quv qismidan oling).
- **Kesishmani jazolash.** Ridge'da bias (intercept) odatda jazolanmaydi.
- **Yomon shartlangan bazis.** Yuqori darajali `x^k` ustunlari deyarli bir xil — son jihatdan portlash. Ortogonal bazis (Legendre) yoki regulyarizatsiya ishlating.
- **Variance'ni kamaytirmoqchi bo'lib bias'ni oshirib yuborish** (λ juda katta).

## 7. Tajribadan olingan saboq: nega x ni stratifikatsiyalaymiz?

Dastlab x ni oddiy U(0,1) dan oldim va yuqori darajalarda variance 10⁵ gacha portladi: tasodifan nuqtalar orasida katta bo'shliq qolsa, ko'phad shu bo'shliqda cheksiz tebranadi (Runge effekti). Bu ham haqiqiy hodisa, lekin dekompozitsiyani ko'rsatishni buzadi. Stratifikatsiya (har bo'lakdan bittadan nuqta) buni yumshatadi. Real loyihada esa bu — ma'lumot qamrovi (coverage) muhimligini ko'rsatadi.

## 8. Intervyu savollari

1. **Bias-variance kelishuvi nima?** — Murakkablik oshsa bias kamayadi, variance oshadi; umumiy xato U-shaklli egri chiziq beradi, minimumi optimal murakkablikda.
2. **Ko'proq ma'lumot qaysi qismni kamaytiradi?** — Asosan variance'ni; bias'ni emas (model sinfi o'zgarmasa).
3. **Regulyarizatsiya nega yordam beradi?** — Koeffitsientlarni cheklab variance'ni kamaytiradi, evaziga bir oz bias qo'shadi; sof foyda odatda musbat.
4. **Random forest nega ishlaydi?** — Chuqur daraxtlar past bias, yuqori variance; ko'p daraxt o'rtachasi (bagging) variance'ni kamaytiradi, bias deyarli o'zgarmaydi.
5. **Train xatosi past, test xatosi yuqori — nima qilasiz?** — Yuqori variance (overfit): ko'proq ma'lumot, regulyarizatsiya, sodda model, ansambl. Ikkalasi ham yuqori bo'lsa — yuqori bias: murakkabroq model/yaxshi belgilar.

## 9. Mashqlar

1. **(Oson)** `n_train` ni 25 dan 100 ga oshirib, daraja=12 uchun variance qanday o'zgarishini o'lchang. Nega kamayadi?
2. **(O'rta)** Shovqin `σ` ni 0.1 va 0.6 qilib sinab ko'ring. Optimal daraja o'zgaradimi? Test MSE ning pastki chegarasi qanday o'zgaradi?
3. **(Qiyin)** `scikit-learn` ning `DecisionTreeRegressor` (max_depth 1..10) va `RandomForestRegressor` uchun xuddi shu bias/variance tajribasini bajaring; random forest variance'ni qanchaga kamaytirishini grafikda ko'rsating.

## 10. Xulosa va qo'shimcha manbalar

Xato = bias² + variance + shovqin. Model murakkabligi va regulyarizatsiya shu uch qismning nisbatini boshqaradi. Yaxshi mashqchi avval xatoning qaysi qismi katta ekanini tashxis qiladi, keyin shunga mos dori beradi.

Manbalar:
- Hastie, Tibshirani, Friedman — *The Elements of Statistical Learning*, 7.3-bo'lim (bias-variance).
- Geman, Bienenstock, Doursat (1992) — *Neural Networks and the Bias/Variance Dilemma*.
- scikit-learn hujjatlari: "Ridge regression", "Underfitting vs. Overfitting".
