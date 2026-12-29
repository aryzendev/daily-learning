# 2026-12-29 — Bayes regressiyasi va MCMC (Metropolis-Hastings)

**Tanlov asosi:** navbat 3-yo'nalishda (matematik asos). 12-17 dagi MLE/MAP "nuqtaviy" baho berdi; bugun
undan keyingi qadam — butun posterior taqsimot va uni namuna olish (sampling) orqali topish. Bu mavzu hali o'tilmagan.

## Bugun nima qilindi
Gauss shovqinli, Gauss priorli 7-darajali polinom regressiyasining posteriorini ikki yo'l bilan topdik:
yopiq formula va NumPy'da noldan yozilgan Metropolis-Hastings (4 zanjir, adaptiv kovariatsiya). Bashorat
taqsimoti va 95% oraliq qamrovini, evidence (marginal ehtimollik) orqali model darajasini tanlashni tekshirdik.
Hammasi testlar bilan tasdiqlandi (7/7).

## Natijalar
- Posterior o'rtacha vs `sklearn.Ridge(alpha=s2/t2)`: max farq 4.7e-13.
- Evidence vs `scipy.multivariate_normal.logpdf`: farq < 1e-8 (test).
- MCMC (4 zanjir x 40000): R-hat ≤ 1.002, o'rtacha farqi ≤ 0.061 posterior std, std nisbati 0.965–0.994, qabul darajasi 0.32–0.35.
- **Izotrop taklif** (oddiy N(0, I)): min ESS = 20 / 160000 — juda sust aralashadi (posterior kovariatsiya sharti ~4.5e4).
  **Adaptiv kovariatsiya**: min ESS = 861 (~40 baravar yaxshi), lekin baribir ~0.5% — MCMC shu muammoda analitik yechimdan ancha qimmat.
- Test RMSE 0.365; 95% bashorat oralig'i qamrovi 0.940 (400 test nuqta; nazariy 0.95 ga yaqin, model sin ga noaniq mos).
- Evidence eng yaxshi daraja: 3 (log-evidence −15.0); test RMSE darajalar 3–9 da 0.357–0.388, ya'ni evidence test ma'lumotsiz sodda va yaxshi modelni topdi. Daraja 10 da test RMSE 0.435 ga sakradi (bitta tajribaga xos shovqin).

**Halol eslatma:** MCMC o'rtachasi bilan analitik o'rtacha orasidagi absolyut farq (~0.2 gacha) parametr tarqalishi (std ~0.3–1.1) yonida kichik, lekin ESS pastligi tufayli noaniqlik bor. Izotrop zanjir bilan bu farq kattaroq edi.

## Nima uchun bu muhim
Noaniqlikni baholash (tibbiyot, moliya, faol o'rganish, Bayes optimizatsiyasi), regulyarizatsiyani priordan
tushunish va murakkab (konjugat bo'lmagan) modellarda MCMC/Bayes xulosa chiqarishga o'tish uchun asos.

## Asosiy tushunchalar
- Posterior ∝ likelihood × prior; konjugat holatda yopiq Gauss.
- Bashorat taqsimoti: dispersiya = shovqin + parametr noaniqligi.
- Metropolis-Hastings: qabul ehtimoli min(1, p(w')/p(w)); normallashtiruvchi konstanta kerak emas.
- Warmup, qabul darajasi (~0.234), R-hat, ESS.
- Evidence — Occam ustaradek avtomatik murakkablik jazosi.

## Ertaga
Navbat 1-yo'nalishda (Klassik ML): masalan, kross-validatsiya va gradient-bo'lmagan giperparametr qidiruvi yoki k-NN / ehtimollik kalibratsiyasi.
