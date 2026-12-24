<div class="cover" markdown="1">

# Naive Bayes — noldan

**Sana:** 2026-12-24 · **Daraja:** boshlang'ich–o'rta · **O'qish vaqti:** ~30 daqiqa

Klassik ML — ehtimoliy klassifikatorlar

</div>

## 1. Kirish
Elektron xat spammi yoki yo'qmi? Hujjat qaysi mavzuga tegishli? **Naive Bayes** — shu kabi tasnif (classification) masalalari uchun eng sodda va tez ehtimoliy model. U o'qitish uchun ma'lumotni faqat bir marta sanab chiqadi, gradient tushish kerak emas.

## 2. Intuitsiya
Spam xatlarda "bepul", "yutuq" so'zlari tez-tez uchraydi. Yangi xatda shu so'zlar bo'lsa, spam ehtimoli oshadi. Har bir so'z o'z "ovozini" beradi, ovozlar ko'paytiriladi. "Sodda" (naive) deyilishi sababi: so'zlar bir-biriga bog'liq emas deb faraz qilinadi (aslida bog'liq, lekin model baribir ko'pincha yaxshi ishlaydi).

## 3. Matematika
Bayes teoremasi: `P(c|x) = P(c) · P(x|c) / P(x)`
- `c` — sinf, `x = (x_1..x_d)` — belgilar,
- `P(c)` — apriori (prior) ehtimol: sinf ulushi,
- `P(x|c)` — to'g'rilik (likelihood),
- `P(x)` — hamma sinflar uchun bir xil, shuning uchun taqqoslashda tashlanadi.

Mustaqillik farazi: `P(x|c) = Π_j P(x_j|c)`. Bashorat: `ĉ = argmax_c [ log P(c) + Σ_j log P(x_j|c) ]`.

**Variantlar:**
- *Gauss:* `P(x_j|c) = N(μ_cj, σ²_cj)`; `μ`, `σ²` — sinf ichidagi o'rtacha va dispersiya.
- *Multinomial* (so'z soni): `θ_cj = (N_cj + α) / (N_c + α·d)`, `N_cj` — j-so'zning c sinfdagi umumiy soni, `α` — Laplas tekislash.
- *Bernoulli* (so'z bor/yo'q): `p_cj = (n_cj + α)/(n_c + 2α)`; so'z *yo'q* bo'lishi ham `log(1−p)` bilan hissa qo'shadi.

**Kichik misol.** Sinf 0 da `x = [1, 3]`, sinf 1 da `x = [10, 12]`. Mos ravishda `μ = 2` va `11`, `σ² = 1`. `x = 2.5` uchun sinf 0 ning z-bali 0.5, sinf 1 niki 8.5 — sinf 0 yutadi.

**Laplas tekislash.** Agar so'z sinfda hech uchramasa, `P=0` bo'ladi va butun ko'paytma nolga tushadi. `α=1` har so'zga "soxta" bitta sanoq qo'shadi.

**Log-fazo.** 400 ta 1e-3 ko'paytmasi kompyuterda 0.0 bo'ladi (underflow), logarifmlar yig'indisi esa −2763.1. Normallashtirish uchun log-sum-exp: `log Σ e^{a_i} = m + log Σ e^{a_i − m}`, `m = max a`.

## 4. Bosqichma-bosqich kod
**1-qadam: log-sum-exp** (`src/naive_bayes.py`):
```python
def logsumexp(a, axis=1):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)
```
**2-qadam: prior** — sinflarni sanab, ulushning logarifmini olamiz: `np.log(counts / counts.sum())`.

**3-qadam: Gauss fit** — har sinf uchun `theta_ = Xc.mean(0)`, `var_ = Xc.var(0)`, so'ng barqarorlik uchun `var_ += 1e-9 · X.var(0).max()`.

**4-qadam: Gauss ball:**
```python
ll = -0.5 * np.sum(np.log(2*np.pi*var[c]) + (X - theta[c])**2 / var[c], axis=1)
score = class_log_prior[c] + ll
```
**5-qadam: Multinomial** — `sm = counts + alpha`, `log_prob = log(sm) − log(sm.sum(1))`; ball = `X @ log_prob.T + log_prior` (bitta matritsa ko'paytmasi).

**6-qadam: Bernoulli** — avval `X>0` (ikkilik), `ball = Xb @ (log p − log(1−p)).T + Σ log(1−p) + log_prior`.

**7-qadam: ehtimol** — `predict_proba = exp(ball − logsumexp(ball))`.

## 5. Natijalar va grafiklar
| Tajriba | Mening | sklearn |
|---|---|---|
| GaussNB, saraton | 0.9240 | 0.9240 |
| MultinomialNB, digits | 0.8963 | 0.8963 |
| BernoulliNB, digits | 0.8611 | 0.8611 |

Ehtimollar farqi 2e-15 — versiyalar amalda bir xil.

![Qaror chegarasi](figures/qaror_chegarasi.png)
Moons ma'lumotida GaussNB egri chegarani faqat silliq ellipslar bilan yaqinlashtiradi; belgilar sinf ichida bog'liq bo'lgani uchun model cheklangan.

![Chalkashlik matritsasi](figures/chalkashlik.png)
Eng ko'p xato: 5→9 va 8→1 (7 tadan), keyin 2→1, 1→9, 3→8 (4 tadan). Piksel yorqinligi mustaqil deb olinadi, shuning uchun fazoviy tuzilma (qo'shni piksellar) hisobga olinmaydi.

![Alpha ta'siri](figures/alpha_taasiri.png)
Digits'da alpha ta'siri kichik (0.894→0.900), chunki nol sanoqlar kam; siyrak matnda ta'siri katta.

![Kalibrlash](figures/kalibrlash.png)
NB ehtimollari ortiqcha ishonchli: mustaqillik farazi dalillarni "ikki marta sanaydi".

## 6. Ko'p uchraydigan xatolar
- **Nol ehtimollik:** `α=0` bo'lsa, mini-korpusda 15 ta `−inf` va `nan` ball chiqdi.
- **Underflow:** ehtimollarni to'g'ridan-to'g'ri ko'paytirish; doim logarifm ishlating.
- **Noto'g'ri variant:** uzluksiz belgiga Multinomial, so'z sonlariga Gauss — bu zaif natija beradi.
- **Ehtimolga ortiqcha ishonish:** NB ehtimollari kalibrlanmagan; faqat tartib (ranking) ishonchli.
- **Bernoulli'da ikkilikka o'tkazishni unutish:** bu dars davomida aniqlik 0.10 ga tushdi (xato `fit` ichida edi).

## 7. Intervyu savollari
1. **Nega "naive"?** Belgilar sinf berilganda shartli mustaqil deb faraz qilinadi.
2. **Laplas tekislash nima uchun kerak?** Ko'rilmagan so'z nol ehtimollik berib, butun ko'paytmani nolga tushirmasligi uchun.
3. **Generativ va diskriminativ model farqi?** NB `P(x,c)` ni modellaydi, logistik regressiya esa to'g'ridan-to'g'ri `P(c|x)` ni.
4. **Belgilar bog'liq bo'lsa nima bo'ladi?** Tasnif ko'pincha yaxshi qoladi, ammo ehtimollar ortiqcha ishonchli bo'ladi.
5. **Nega log-fazoda hisoblanadi?** Underflow oldini olish va ko'paytmani yig'indiga aylantirish uchun.

## 8. Mashqlar
1. **(Oson)** `GaussianNB` ni 2 sinfli 1D ma'lumotda qo'lda hisoblab, `predict_proba` bilan solishtiring.
2. **(O'rta)** O'zingiz 20 ta jumladan spam/ham korpusi tuzing va `MultinomialNB` bilan o'qiting; `alpha` ni 0.01…5 oralig'ida o'zgartirib, kross-validatsiya aniqligini chizing.
3. **(Qiyin)** `ComplementNB` yoki TF-IDF bilan Multinomial NB'ni yozing va nomutanosib sinflarda oddiy variant bilan solishtiring.

## 9. Xulosa va qo'shimcha manbalar
Naive Bayes — Bayes teoremasi + mustaqillik farazi: tez, sodda, kam ma'lumotda yaxshi bazaviy model. Kuchsiz tomoni — kalibrlanmagan ehtimollar.
- scikit-learn hujjatlari: https://scikit-learn.org/stable/modules/naive_bayes.html
- Manning, Raghavan, Schütze — *Introduction to Information Retrieval*, Naive Bayes boblari.
