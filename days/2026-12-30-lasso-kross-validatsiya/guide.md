<div class="cover" markdown="1">

# Lasso, Elastic Net va kross-validatsiya — noldan

**Sana:** 2026-12-30 · **Daraja:** o'rta · **O'qish vaqti:** ~40 daqiqa

Klassik ML — regulyarizatsiya (L1/L2) va giperparametr tanlash

</div>

## 1. Kirish
Tasavvur qiling: 150 bemor, har biri uchun 40 ta tahlil natijasi, lekin kasallik og'irligiga aslida faqat 6 tasi ta'sir qiladi. Oddiy chiziqli regressiya (OLS) hamma 40 tasiga og'irlik beradi va shovqinga moslashib ketadi (overfitting). Bizga kerak: (1) keraksiz belgilarni **avtomatik o'chiradigan** model, (2) "qanchalik qattiq jazolash kerak?" degan sozlamani **halol** tanlash usuli. Birinchisi — **Lasso**, ikkinchisi — **kross-validatsiya (cross-validation, CV)**.

## 2. Intuitsiya
Modelga "byudjet" beramiz: koeffitsientlar yig'indisi kichik bo'lsin. Byudjet tor bo'lsa, model faqat eng foydali belgilarga pul sarflaydi, qolganlariga 0 beradi. L2 jazo (Ridge) byudjetni hamma belgiga **mayda bo'lib** tarqatadi, L1 jazo (Lasso) esa **bir nechtasini tanlab**, qolganini nolga tushiradi. Sababi geometrik: L1 chegarasi "uchli" (romb), yechim ko'pincha uchlarga, ya'ni o'qlarga tushadi.

Jazo kuchi (alpha) ni qanday tanlaymiz? Ma'lumotni K bo'lakka bo'lamiz; har bo'lakni navbat bilan "yashirib", qolganida o'qitamiz va yashirilganda xatoni o'lchaymiz. O'rtacha xato eng kichik alpha — yaxshi tanlov.

## 3. Matematika
Maqsad funksiyasi (scikit-learn bilan bir xil):

`J(w, b) = (1/2n)·Σᵢ (yᵢ − xᵢ·w − b)² + α·( ρ·Σⱼ|wⱼ| + ½(1−ρ)·Σⱼ wⱼ² )`

- `n` — namunalar soni, `w` — koeffitsientlar vektori, `b` — erkin had (intercept)
- `α ≥ 0` — jazo kuchi; `ρ` (l1_ratio) — L1 ulushi: ρ=1 Lasso, ρ=0 Ridge, oralig'i Elastic Net.

**Koordinata tushishi (coordinate descent).** Bir vaqtda faqat bitta `wⱼ` ni optimallaymiz, qolganlarini qotiramiz. Bir o'zgaruvchili masalaning yechimi yopiq:

`ρⱼ = (1/n)·xⱼ·r + zⱼ·wⱼ_eski`, bunda `r = y − Xw` (qoldiq), `zⱼ = (1/n)·‖xⱼ‖²`

`wⱼ_yangi = S(ρⱼ, αρ) / (zⱼ + α(1−ρ))`, `S(a, g) = sign(a)·max(|a| − g, 0)` — **yumshoq bo'sag'a (soft-thresholding)**.

Mayda misol: `ρⱼ = 0.8`, `αρ = 1.0` bo'lsa, `S = 0` → koeffitsient nol. `ρⱼ = 2.5` bo'lsa `S = 1.5` — kichrayadi, lekin nolga tushmaydi.

**alpha_max.** `α_max = max|Xcᵀ·yc| / (n·ρ)` — undan katta alpha'da hamma `w = 0`. Yo'lni shu qiymatdan boshlab, alpha'ni kamaytirib boramiz.

**KKT shartlari** (to'g'riligini tekshirish): `wⱼ ≠ 0` da `(1/n)·xⱼ·r = α·sign(wⱼ)`; `wⱼ = 0` da `|(1/n)·xⱼ·r| ≤ α`.

**1-SE qoidasi.** `SE = std(foldlar xatosi)/√K`. Xatosi `min + SE` dan oshmaydigan eng katta alpha (eng sodda model)ni tanlaymiz.

## 4. Bosqichma-bosqich kod
**1-qadam. Yumshoq bo'sag'a:**
```python
def soft_threshold(z, g):
    return np.sign(z) * np.maximum(np.abs(z) - g, 0.0)
```
**2-qadam. Markazlashtirish** (intercept ni alohida hal qilish): `Xc = X − mean(X)`, `yc = y − mean(y)`, oxirida `b = mean(y) − mean(X)·w`.

**3-qadam. Koordinata sikli** — qoldiqni `O(n)` da yangilaymiz, har safar `Xw` ni qayta hisoblamaymiz:
```python
for j in range(p):
    w_old = w[j]
    rho = Xc[:, j] @ r / n + col_sq[j] * w_old
    w_new = soft_threshold(rho, l1) / (col_sq[j] + l2)
    r -= Xc[:, j] * (w_new - w_old)
    w[j] = w_new
```
Eng katta o'zgarish `tol` dan kichik bo'lguncha takrorlaymiz.

**4-qadam. Yo'l (path) va warm start:** alpha'larni `α_max` dan kichigiga qarab tartiblab, har birini oldingi yechimdan boshlab yechamiz — tez yaqinlashadi.

**5-qadam. K-fold CV:** indekslarni aralashtirib `K` bo'lakka bo'lamiz. Har bo'lakda **o'quv qismidan** o'rtacha va std hisoblab standartlaymiz (validatsiya shu statistikalar bilan o'zgartiriladi), yo'lni o'qitamiz, validatsiya MSE'sini yig'amiz.

**6-qadam. Tanlash:** `alpha_min` — eng kichik o'rtacha xato; `1-SE` — undan oddiyroq.

## 5. Natijalar va grafiklar
Noldan yozilgan kod `sklearn.Lasso` bilan **3.8e-10** aniqlikda mos (alpha=0.15), Elastic Net bilan 5.6e-10.

![Lasso yo'li](figures/lasso_yoli.png)

Chapda: alpha kamaygan sari koeffitsientlar birin-ketin "uyg'onadi". Qizil (haqiqiy) belgilar birinchi bo'lib nolmas bo'ladi. O'ngda nolmas koeffitsientlar soni 0 dan 40 gacha o'sadi.

![CV egri chizig'i](figures/cv_egri.png)

CV xatosi "U" shaklida: alpha juda katta bo'lsa underfitting, juda kichik bo'lsa overfitting. Yashil chiziq (1-SE) 15 belgi, qizil (min) 28 belgi tanladi.

![Koeffitsientlar](figures/koeffitsientlar.png)

OLS koeffitsientlari shovqinli, Lasso'niki haqiqiyga yaqinroq (lekin kichrayish tufayli biroz past).

Test MSE (ideal ≈ 4.0): OLS **8.66**, Lasso(min) **4.82**, Lasso(1-SE) **3.84**. Haqiqiy 6 ta belgining 6 tasi ham topildi, ammo soxta belgilar: 22 (min) va 9 (1-SE). Sabab: belgilar o'zaro korrelyatsiyali — Lasso aniq tanlay olmaydi.

![Elastic Net](figures/elastic_net_guruh.png)

5 ta deyarli bir xil belgida Lasso tasodifan bittasini kuchaytiradi (`[0, 1.71, 0, 2.87, 0.44]`), Elastic Net esa teng taqsimlaydi (`≈1.0` har biriga, haqiqiy qiymat 1).

**Halol eslatma:** diabetes ma'lumotida (10 belgi, n katta) Lasso OLS'dan yaxshi emas edi (MSE 3122–3158 vs 3097). Regulyarizatsiya har doim yordam bermaydi — belgilar kam va namunalar ko'p bo'lsa foyda kichik.

## 6. Ko'p uchraydigan xatolar
- **Ma'lumot sizib chiqishi (data leakage):** butun to'plamda standartlab, keyin CV qilish. To'g'ri: standartlash har bo'lak ichida.
- **Standartlamaslik:** L1/L2 jazo belgilar shkalasiga sezgir; kattaroq shkaladagi belgi arzon jazolanadi.
- **Test to'plamida alpha tanlash:** test xatosi optimistik bo'lib qoladi. Test faqat oxirida bir marta.
- **Lasso tanlagan belgilarni "sabab" deb talqin qilish:** korrelyatsiyali belgilarda tanlov beqaror.
- **Intercept'ni jazolash:** erkin had jazolanmaydi (biz markazlashtirib hal qilamiz).
- **1-SE ni unutish:** `alpha_min` ko'pincha ortiqcha belgi qoldiradi (bizda 22 soxta).

## 7. Intervyu savollari
1. **Nega Lasso koeffitsientlarni aynan nolga tushiradi, Ridge esa yo'q?** L1 chegarasi o'qlarda uchli; maqsad funksiyasining konturi ko'pincha shu uchga tegadi. Bundan tashqari, yumshoq bo'sag'ada `|ρⱼ| ≤ α` bo'lsa yechim aynan 0. L2 da gradient `w` ga proporsional, nolga yetmaydi.
2. **Korrelyatsiyali belgilarda Lasso nima qiladi?** Bittasini ixtiyoriy tanlab, boshqalarini tashlaydi (beqaror). Elastic Net L2 qo'shib guruhni birga saqlaydi.
3. **K-fold CV da K qanday tanlanadi?** Odatda 5 yoki 10: K katta → ko'proq o'quv ma'lumoti (kam bias) lekin qimmatroq va dispersiyasi yuqoriroq; K kichik → tezroq, lekin bahosi pessimistikroq.
4. **1-SE qoidasi nima uchun?** CV xatosi shovqinli; statistik jihatdan eng yaxshidan farq qilmaydigan eng sodda modelni afzal ko'ramiz.
5. **Nega Lasso uchun belgilarni standartlash kerak?** Jazo koeffitsient kattaligiga qo'yiladi; shkala o'zgarsa koeffitsient ham o'zgaradi, ya'ni jazo adolatsiz bo'ladi.

## 8. Mashqlar
1. **(Oson)** `soft_threshold` ni qo'lda `z = [−3, −0.5, 2]`, `g = 1` uchun hisoblang, keyin kod bilan tekshiring.
2. **(O'rta)** `kfold_indices` yordamida K=10 bilan CV'ni qayta ishga tushiring; `alpha_min` va 1-SE tanlovi K=5 ga nisbatan qanday o'zgaradi? Natijani yozing.
3. **(Qiyin)** Ikki bosqichli "relaxed Lasso" yozing: Lasso bilan belgilarni tanlang, keyin faqat shu belgilar ustida OLS o'qiting. Sintetik ma'lumotda test MSE ni Lasso(1-SE) bilan solishtiring; kichrayish bias'i kamayadimi?

## 9. Xulosa va qo'shimcha manbalar
- L1 → siyraklik va belgi tanlash; L2 → barqarorlik; Elastic Net — ikkalasi.
- Koordinata tushishi + soft-thresholding + warm start — tez va oddiy algoritm.
- Giperparametr — faqat CV bilan, standartlash har bo'lak ichida; 1-SE — oddiylik uchun.
- Regulyarizatsiya hamma joyda yordam bermaydi: halol baholang.

Manbalar: Friedman, Hastie, Tibshirani, "Regularization Paths for Generalized Linear Models via Coordinate Descent" (J. Stat. Softw., 2010); Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*, 3-bob; scikit-learn hujjatlari (`Lasso`, `ElasticNet`, `LassoCV`).
