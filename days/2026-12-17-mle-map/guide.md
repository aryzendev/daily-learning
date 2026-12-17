<div class="cover" markdown="1">

# MLE va MAP

**Yo'qotish funksiyalari ehtimollikdan qanday chiqadi**

Sana: 2026-12-17 · Daraja: o'rta · O'qish vaqti: ~50 daqiqa

Yo'nalish 3: matematik asos

</div>

## 1. Kirish

Siz regressiyada MSE, klassifikatsiyada kross-entropiya, ortiqcha moslashuvga qarshi Ridge yoki Lasso ishlatasiz. Lekin nega aynan shular? Nega kvadrat xato, modulga emas? Nega Ridge'dagi jarima `λ‖w‖²`? Javob: bu formulalar tasodifiy emas, ular **ehtimoliy modeldan** kelib chiqadi. Real hayotda bu sizga shovqin turiga qarab yo'qotishni tanlash, λ ni mantiqli sozlash va modelga oldindan bilimni kiritish imkonini beradi.

## 2. Intuitsiya

Tanga 4 marta tashlandi: 3 gerb, 1 raqam. Ma'lumotga eng mos keladigan gerb ehtimoli 3/4 — bu **MLE**: "ma'lumotni eng ko'p ehtimol qiladigan parametr". Lekin siz tanga oddiy ekanini bilasiz va 4 ta tashlash uchun 0.75 ga ishonmaysiz. Oldindan ishonchni ("prior") hisobga olsangiz, javob 0.5 tomon tortiladi (**MAP**). Ma'lumot ko'paygan sari ma'lumot priordan kuchliroq bo'ladi.

![tanga](figures/tanga.png)

Rasm: ko'k — likelihood (cho'qqisi 0.75), to'q sariq — prior (cho'qqisi 0.5), qalin — posterior (cho'qqisi 0.583).

## 3. Matematika

Belgilar: `D` — ma'lumot, `w` — model parametrlari, `p(D|w)` — likelihood, `p(w)` — prior, `σ²` — shovqin dispersiyasi, `τ²` — prior dispersiyasi.

- **MLE:** `ŵ = argmax log p(D|w) = argmin [−log p(D|w)]`. Manfiy log-likelihood (NLL) — bu yo'qotish.
- **MAP:** `ŵ = argmin [−log p(D|w) − log p(w)]`. Ya'ni yo'qotish + jarima.

**(a) Gauss shovqini.** `y = wᵀx + ε`, `ε ~ N(0, σ²)`. Unda
`NLL = n/2·log(2πσ²) + (1/2σ²)·Σ(yᵢ − wᵀxᵢ)²` — w ga bog'liq qism aynan kvadratlar yig'indisi. **MSE = Gauss MLE.**

**(b) Gauss prior.** `w ~ N(0, τ²I)` ⇒ `−log p(w) = ‖w‖²/(2τ²) + const`. Jami: `(1/2σ²)·SSE + ‖w‖²/(2τ²)`. 2σ² ga ko'paytirsak: `SSE + λ‖w‖²`, bunda **`λ = σ²/τ²`** — bu aynan Ridge. Yechim: `w = (XᵀX + λI)⁻¹Xᵀy`.

**(c) Laplas prior.** `p(wⱼ) ∝ exp(−|wⱼ|/b)` ⇒ jarima `‖w‖₁/b` — bu Lasso. sklearn'dagi `1/(2n)‖y−Xw‖² + α‖w‖₁` maqsadiga mos `α = σ²/(n·b)`.

**(d) Bernulli + sigmoid.** `P(y=1|x) = σ(wᵀx)`. `NLL = −Σ[y log p + (1−y) log(1−p)]` — **kross-entropiya = Bernulli MLE**. Gradient: `Xᵀ(σ(Xw) − y)`. Gauss prior bilan qo'shimcha `w/τ²`; sklearn'da `C = τ²`.

**(e) Beta-Bernulli.** `k` gerb, `n` tashlash, prior `Beta(a,b)`: posterior `Beta(a+k, b+n−k)`, MAP = `(a+k−1)/(a+b+n−2)`. Misol: k=3, n=4, a=b=5 ⇒ (5+3−1)/(5+5+4−2) = 7/12 = 0.583.

## 4. Bosqichma-bosqich kod

Hammasi `src/mle_map.py` da.

**1-qadam: tanga.**
```python
def tanga_mle(k, n):            return k / n
def tanga_map(k, n, a, b):      return (a + k - 1) / (a + b + n - 2)
```
**2-qadam: Gauss NLL va MLE (normal tenglama)** — `gauss_nll` NLL ni hisoblaydi, `mle_chiziqli` `XᵀXw = Xᵀy` ni yechadi.

**3-qadam: MAP = Ridge.**
```python
def map_gauss_prior(X, y, sigma2, tau2):
    lam = sigma2 / tau2
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
```
**4-qadam: Lasso (ISTA).** Silliq qismga gradient qadami, keyin `soft_threshold` (|z| − t bilan kesish) — shu tufayli koeffitsientlar aniq nolga tushadi.
```python
w = soft_threshold(w - g / L, alpha / L)
```
**5-qadam: logistik MAP.** `logreg_map` — gradient tushish: `g = Xᵀ(σ(Xw) − y) + w/τ²`. Qadam `1/L`, `L = 0.25·λmax(XᵀX) + 1/τ²`.

## 5. Natijalar va grafiklar

| Solishtirma | Natija |
|---|---|
| Ridge (MAP) vs sklearn | farq 2.2e-15 |
| Lasso (ISTA) vs sklearn | farq 2.7e-15, 5/8 koeffitsient nol |
| LogReg MAP vs sklearn (C=2) | farq 3.2e-8 |
| ‖w‖: MLE → MAP | 4.03 → 3.13 |

![ridge](figures/ridge_map.png)

τ² kichik (prior kuchli) bo'lsa barcha koeffitsientlar nolga siqiladi, τ² katta bo'lsa OLS yechimiga yaqinlashadi.

![lasso](figures/lasso_map.png)

Laplas prior ko'p koeffitsientni aniq nol qiladi. E'tibor: haqiqiy qiymati 0.5 bo'lgan 5-koeffitsient ham yo'qoldi — sparsity bias evaziga keladi.

![logreg](figures/logreg_mle_map.png)

n=15 da MAP 0.723, MLE 0.709; n=200 da farq yo'q (0.822 vs 0.823). Prior faqat ma'lumot kam bo'lganda foydali.

## 6. Ko'p uchraydigan xatolar

1. **λ ni ma'nosiz tanlash.** λ = σ²/τ² ekanini bilmaslik: shovqin ko'p bo'lsa (σ² katta) yoki prior ishonchli bo'lsa (τ² kichik) λ ni oshirish kerak.
2. **Ayrilgan (separable) ma'lumotda MLE.** Logistik regressiyada klasslar to'liq ajralsa, ‖w‖ → ∞ (MLE mavjud emas). L2 jarima buni tuzatadi.
3. **Gradient qadamini noto'g'ri tanlash.** Bugun o'zim shu xatoni qildim: lr = 4/L tebranishga olib keldi, natija sklearn'dan farq qildi. Qadam ≤ 1/L bo'lsin; "gradient ≈ 0" tekshiruvini qo'shing.
4. **Bias (intercept) ni ham jarimalash.** Odatda bias jazolanmaydi; bugungi kodda bias ustuni yo'q (markazlashtirilgan ma'lumot), sklearn'da `fit_intercept=False` ishlatildi.
5. **MAP ni "to'liq Bayes" deb o'ylash.** MAP — posteriorning bitta nuqtasi (moda), butun taqsimot emas.

## 7. Intervyu savollari

1. **MSE nima uchun ishlatiladi?** Shovqin Gauss deb faraz qilsak, MSE minimallash = MLE.
2. **Ridge va Lasso'ning ehtimoliy ma'nosi?** Ridge = Gauss prior bilan MAP; Lasso = Laplas prior bilan MAP. Laplas cho'qqisi 0 da o'tkir, shuning uchun nol yechim chiqadi.
3. **MLE va MAP farqi?** MAP prior qo'shadi; prior tekis bo'lsa MAP = MLE; n → ∞ da farq yo'qoladi.
4. **Kross-entropiya qayerdan keladi?** Bernulli likelihood ning manfiy logarifmidan.
5. **λ ni qanday sharhlaysiz?** λ = σ²/τ²: shovqin dispersiyasining prior dispersiyasiga nisbati.

## 8. Mashqlar

1. **(oson)** Tanga uchun k=9, n=10 va Beta(2,2) prior bilan MLE va MAP ni qo'lda hisoblang, so'ng `tanga_map` bilan tekshiring.
2. **(o'rta)** Gauss o'rniga Laplas shovqini (`ε ~ Laplace(0,b)`) qo'ying. NLL nimaga aylanadi? Gradient tushish bilan MAE ni minimallashtiring va outlier'li ma'lumotda OLS bilan solishtiring.
3. **(qiyin)** Logistik regressiya uchun `tau2` ni kross-validatsiya bilan tanlang va o'rtacha test aniqligi n bo'yicha qanday o'zgarishini chizing. Natijani `C = τ²` orqali sklearn `LogisticRegressionCV` bilan solishtiring.

## 9. Xulosa va qo'shimcha manbalar

Yo'qotish funksiyasi = ehtimoliy modelning manfiy logarifmi; regulyarizatsiya = prior. Bu nuqtai nazar MSE, kross-entropiya, Ridge va Lasso ni bitta qolipga soladi.

Manbalar: C. Bishop, *Pattern Recognition and Machine Learning*, 1 va 3-boblar; K. Murphy, *Probabilistic Machine Learning: An Introduction* (bepul: probml.github.io); scikit-learn hujjatlari (Ridge, Lasso, LogisticRegression).
