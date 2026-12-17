# 2026-12-17 — MLE va MAP: yo'qotish funksiyalarining ehtimoliy kelib chiqishi

**Nega bu mavzu:** yo'nalish 3 (matematik asos) navbatda edi. Bias-variance (12-11) xatoni tahlil qildi; Ridge (12-09), logistik regressiya (12-12) va regulyarizatsiya oldingi kunlarda "tayyor formula" sifatida keldi. Bugun ularning hammasi bitta g'oyadan chiqishini ko'rsatamiz.

## Bugun nima qilindi
Maksimal ehtimollik (MLE, maximum likelihood estimation) va maksimal aposteriori (MAP, maximum a posteriori) baholashni noldan yozdik. Ko'rsatildi: Gauss shovqini ⇒ MSE (MLE = OLS); Gauss prior ⇒ Ridge (λ = σ²/τ²); Laplas prior ⇒ Lasso; Bernulli ⇒ kross-entropiya; Gauss prior + Bernulli ⇒ L2-logistik regressiya (sklearn `C = τ²`). Hammasi scikit-learn bilan solishtirildi, 6 ta test o'tdi.

## Natijalar
- Tanga (4 tashlashda 3 gerb), Beta(5,5) prior: MLE = 0.750, MAP = 0.583 (yopiq formula numerik maksimum bilan mos).
- Ridge (MAP) vs `sklearn.Ridge`: maksimal farq 2.2e-15; ‖w_MLE‖ = 4.03 → ‖w_MAP‖ = 3.13.
- Lasso (ISTA, noldan) vs `sklearn.Lasso`: maks. farq 2.7e-15; 8 koeffitsientdan 5 tasi aniq nol.
- MAP logistik regressiya vs `sklearn.LogisticRegression(C=2)`: maks. farq 3.2e-8.
- MLE vs MAP test aniqligi (10 belgi, 20 takror o'rtachasi): n=15: 0.709 → 0.723; n=30: 0.732 → 0.750; n=50: 0.778 → 0.791; n=200: 0.823 vs 0.822 (farq yo'qoladi).

**Halol eslatmalar:** (1) birinchi variantda GD qadami (lr) juda katta edi, MAP logistik natija sklearn'dan 0.18 farq qildi — qadamni 1/L ga tuzatdim va testga "MAP nuqtasida gradient ≈ 0" tekshiruvini qo'shdim. (2) Lasso 8-koeffitsientlardan haqiqiy qiymati 0.5 bo'lgan birini ham nolga tushirdi — bu sparsity'ning narxi (bias). (3) MAP ning ustunligi kichik (1–2 punkt) va faqat kam ma'lumotda; katta n da prior ahamiyatsiz bo'ladi.

## Nima uchun bu muhim
Yo'qotish funksiyasini tanlash — bu ma'lumot haqidagi taxminni tanlash. Shovqin og'ir dumli bo'lsa Gauss (MSE) o'rniga Laplas (MAE/Huber) mantiqli; regulyarizatsiya kuchini (λ) prior sifatida sharhlash gipersozlashni tushunarli qiladi; Bayes yondashuvlari (Gauss jarayonlari, VAE) shu poydevorda turadi.

## Asosiy tushunchalar
- Likelihood va log-likelihood; manfiy log-likelihood (NLL) = yo'qotish
- MLE: NLL ni minimallashtirish; MAP: NLL + (−log prior)
- Gauss prior = L2, Laplas prior = L1; λ = σ²/τ²
- Beta-Bernulli qo'shma (conjugate) juftligi
- Ayrilgan ma'lumotda MLE ning cheksizlikka ketishi

## Ertaga
Yo'nalish 1 (klassik ML): k-NN yoki SVM; yoki naive Bayes — bugungi ehtimoliy nuqtai nazarning tabiiy davomi.
