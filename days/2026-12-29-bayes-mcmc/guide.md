<div class="cover" markdown="1">

# Bayes regressiyasi va MCMC noldan

**Metropolis-Hastings, posterior, bashorat noaniqligi, evidence**

Sana: 2026-12-29 · Daraja: o'rta · O'qish vaqti: ~45 daqiqa

</div>

## 1. Kirish

Oddiy regressiya aytadi: "uyning narxi 120 ming". Lekin **qanchalik ishonch bilan?** 5 ta uy bo'yicha o'qitilgan model va 5000 ta uy bo'yicha o'qitilgan model bir xil javob berishi mumkin, ammo ishonchlari butunlay boshqa. Bayes yondashuvi parametr `w` ni bitta son emas, **ehtimollik taqsimoti** deb qaraydi. Natijada bashorat ham "qiymat ± noaniqlik" ko'rinishida bo'ladi.

Real misol: kasallik xavfi modeli. "Xavf 30%" va "xavf 30% ± 25%" — shifokor uchun ikki xil qaror.

## 2. Intuitsiya

1. Ma'lumotni ko'rmasdan oldin `w` haqida taxminimiz bor (**prior**): "koeffitsiyentlar katta bo'lmasa kerak".
2. Ma'lumotni ko'rgach, taxminni yangilaymiz (**posterior**): ma'lumotga mos kelmaydigan `w` lar chiqib ketadi.
3. Bashorat qilganda **bitta** `w` emas, **barcha** mos `w` lar bo'yicha o'rtacha olamiz. Ma'lumotdan uzoqda `w` lar bir-biridan ko'p farq qiladi — noaniqlik o'sadi.

Posterior formulasi oddiy (Gauss) bo'lsa, uni hisoblaymiz. Murakkab bo'lsa, undan **namuna olamiz** (MCMC): ehtimoli yuqori joylarda ko'proq vaqt o'tkazadigan "mast yurish".

## 3. Matematika

Model: `y = X w + ε`, `ε ~ N(0, s2)`; prior: `w ~ N(0, t2·I)`.

![formulalar](figures/formulalar.png)

Belgilar: `X` — belgilar matritsasi (n×d), `y` — nishonlar, `s2` — shovqin dispersiyasi (`σ²`), `t2` — prior dispersiyasi (`τ²`), `m` — posterior o'rtacha, `S` — posterior kovariatsiya.

- **Ridge bilan aloqa:** `m` aynan Ridge yechimi, `alpha = s2/t2` (12-17 dagi MAP). Bayes qo'shimcha ravishda `S` ni ham beradi.
- **Bashorat:** yangi `x*` uchun dispersiya = `s2 + x*ᵀ S x*` — shovqin + parametr noaniqligi.
- **Evidence:** `log p(y) = log N(y | 0, s2·I + t2·X Xᵀ)`. U `w` ni integrallab chiqarib tashlagan ehtimollik; murakkab modellar ma'lumotni "kam ehtimol" qiladi, shuning uchun evidence avtomatik jazolaydi (Occam ustarasi).

**Metropolis-Hastings.** Nishon `p(w|y)` ga proporsional `p̃(w)` (konstantani bilish shart emas):
1. Taklif: `w' = w + step·z`, `z ~ N(0, I)`.
2. Qabul ehtimoli `a = min(1, p̃(w')/p̃(w))`. `u ~ U(0,1)`; `u < a` bo'lsa `w ← w'`, aks holda joyda qolamiz.
3. Zanjirning uzoq muddatli taqsimoti `p(w|y)` bo'ladi (batafsil muvozanat sharti).

Kichik misol: `p̃(w)=e^{-w²/2}`, `w=0`, taklif `w'=1` → `a = e^{-1/2} = 0.61`; `w'=3` → `a = 0.011`. Ya'ni ehtimolli joyga ko'proq o'tamiz.

## 4. Bosqichma-bosqich kod

**1) Polinom belgilar:**
```python
def poly_features(x, degree):
    return np.vander(x, degree + 1, increasing=True)   # [1, x, x^2, ...]
```
**2) Yopiq posterior:**
```python
A = X.T @ X / s2 + np.eye(d) / t2     # aniqlik matritsasi
S = np.linalg.inv(A)
m = S @ X.T @ y / s2
```
**3) Bashorat taqsimoti:**
```python
mean = Xs @ m
var  = s2 + np.einsum("ij,jk,ik->i", Xs, S, Xs)   # shovqin + parametr noaniqligi
```
**4) Metropolis-Hastings yuragi:**
```python
prop = w + step * (L @ rng.normal(size=d))
lp_prop = logp(prop)
if np.log(rng.uniform()) < lp_prop - lp:   # log fazoda: overflow yo'q
    w, lp = prop, lp_prop
```
**5) Warmup va adaptatsiya.** Birinchi qadamlarda `step` qabul darajasi ~0.25 bo'lguncha sozlanadi; so'ng warmup ikkinchi yarmidagi namunalar kovariatsiyasi `Cov = L Lᵀ` ni olib, taklifni `L` bilan "burib" qo'yamiz (`step = 2.38/√d`). Warmup namunalari tashlab yuboriladi.

**6) Evidence:**
```python
C = s2*np.eye(n) + t2 * X @ X.T
logev = -0.5*(n*np.log(2*np.pi) + logdet(C) + y @ solve(C, y))
```

## 5. Natijalar va grafiklar

Sozlama: 25 ta o'qitish nuqtasi, `y = sin(2x) + shovqin (std 0.3)`, 7-darajali polinom, `t2=4`.

![bashorat](figures/bashorat.png)

Kulrang chiziqlar — MCMC posteriordan olingan egri chiziqlar, ko'k band — 95% bashorat oralig'i. Ma'lumotdan uzoqda (|x|>1.5) band **kengayadi**: model "bilmayman" deyapti. Oddiy regressiya buni ko'rsatmaydi.

![gistogramma](figures/posterior_gistogramma.png)

MCMC gistogrammasi (ko'k) analitik Gauss (qizil) bilan mos: o'rtacha farqi ≤ 0.061 posterior std, std nisbati 0.965–0.994.

![trace](figures/trace.png)

To'rt zanjir tarqoq nuqtalardan boshlanib bir joyga yaqinlashadi (R-hat ≤ 1.002).

![evidence](figures/evidence.png)

Evidence daraja 3 ni tanladi (log-evidence −15.0), daraja oshgani sari kamayadi. Test RMSE esa 3–9 darajalar uchun 0.357–0.388; evidence test ma'lumotsiz sodda modelni topdi.

Raqamlar: posterior o'rtacha vs Ridge farqi 4.7e-13; test RMSE 0.365; 95% oraliq qamrovi 0.940; min ESS: izotrop taklif 20, adaptiv kovariatsiya 861 (160000 dan).

## 6. Ko'p uchraydigan xatolar

- **Warmup ni tashlamaslik.** Boshlang'ich qismida zanjir hali posteriorda emas.
- **Bitta zanjirga ishonish.** Kamida 4 ta, tarqoq boshlang'ichdan boshlab R-hat ni tekshiring.
- **Qabul darajasiga e'tibor bermaslik.** ~100% = qadam juda kichik (zanjir sudralyapti), ~0% = qadam juda katta.
- **Korrelyatsiyali parametrlarda izotrop taklif.** Biz buni ko'rdik: ESS atigi 20/160000. Belgilarni markazlash/standartlash yoki kovariatsiya adaptatsiyasi kerak.
- **ESS o'rniga namunalar sonini hisoblash.** 160000 ta namuna 20 ta mustaqil namunaga teng bo'lishi mumkin.
- **Priorni e'tiborsiz qoldirish.** Prior regulyarizatsiya kuchini belgilaydi (`alpha = s2/t2`); noto'g'ri `s2` ham xuddi shunday.
- **Test ma'lumotni evidence/giperparametr tanlashda ishlatish** (data leakage).

## 7. Intervyu savollari

1. **MAP va to'liq Bayes farqi?** MAP — posterior cho'qqisi (bitta nuqta); to'liq Bayes — butun taqsimot bo'yicha o'rtacha, noaniqlikni beradi.
2. **Nega Ridge Bayes nuqtai nazaridan Gauss prior?** Chunki `-log prior = ‖w‖²/(2t2)` va `alpha = s2/t2`.
3. **MCMC da normallashtiruvchi konstanta nega kerak emas?** Qabul ehtimoli `p̃(w')/p̃(w)` nisbat, konstanta qisqaradi.
4. **R-hat va ESS nimani bildiradi?** R-hat — zanjirlar orasidagi va ichidagi dispersiya nisbati (~1 bo'lishi kerak); ESS — mustaqil namunalarga teng son.
5. **Evidence nega ortiqcha murakkablikni jazolaydi?** Murakkab model ehtimolni ko'p ma'lumotlar to'plamiga taqsimlaydi, shuning uchun aynan shu ma'lumotga kamroq ehtimol beradi.

## 8. Mashqlar

1. **(Oson)** `t2` ni 0.1, 4 va 100 ga o'zgartirib posterior o'rtacha va bashorat bandini chizing. Qaysi hol Ridge `alpha` ning qaysi qiymatiga mos?
2. **(O'rta)** `adapt_cov=False` bilan `step` ni qo'lda 0.001, 0.025, 1.0 ga qo'ying: qabul darajasi va ESS jadvalini tuzing.
3. **(Qiyin)** Gauss shovqin o'rniga Student-t shovqin (outlier'larga bardoshli) bilan regressiya posteriorini MCMC bilan toping — yopiq yechim yo'q, lekin kodning faqat `log_posterior` qismi o'zgaradi. Natijani Gauss variant bilan solishtiring.

## 9. Xulosa va qo'shimcha manbalar

- Posterior = likelihood × prior; Gauss konjugat holatda yopiq yechim, Ridge bilan bir xil o'rtacha.
- Bashorat noaniqligi ma'lumotdan uzoqda o'sadi; 95% oraliq qamrovi 0.94.
- MCMC yopiq yechimsiz ham ishlaydi, lekin sust aralashishni R-hat, ESS bilan tekshirish shart.
- Evidence — test to'plamisiz model tanlash vositasi.

Manbalar: Bishop, *Pattern Recognition and Machine Learning*, 3-bob; Gelman va boshq., *Bayesian Data Analysis*; Betancourt, "A Conceptual Introduction to Hamiltonian Monte Carlo" (HMC — keyingi qadam).
