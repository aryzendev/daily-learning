# 2026-12-28 — Variatsion autoenkoder (VAE): ELBO, reparametrizatsiya, KL

Tanlov: Deep Learning navbati. MLP, optimizator, CNN, attention va LSTM o'tilgan; "generativ model" yo'nalishi hali yo'q. VAE 12-17 (MLE/MAP), 12-23 (KL, entropiya) va 12-26 (autograd) kunlariga to'g'ridan-to'g'ri tayanadi: ELBO = kross-entropiya − KL, reparametrizatsiya esa gradient oqimi haqida.

## Bugun nima qilindi
PyTorch'da oddiy autoenkoder (AE) va VAE (Bernoulli dekoder, diagonal Gauss enkoder) `sklearn.digits` (8×8) ustida yozildi. KL ning yopiq formulasi `torch.distributions` bilan, reparametrizatsiya gradienti esa qo'lda hisoblangan hosila bilan tekshirildi. 2D latent fazoda AE va VAE solishtirildi, so'ng latent=8 da β (KL og'irligi) 0, 0.1, 1, 4 bo'yicha 3 seed bilan ablyatsiya qilindi.

## Natijalar
- Testlar: 5/5 o'tdi (KL yopiq formulasi torch bilan 1e-12 mos; reparametrizatsiya gradienti aniq; ELBO kamayadi).
- 2D latent, test rekonstruksiya MSE: AE 0.0357, VAE 0.0385 (VAE biroz yomon — regulyarizatsiya narxi). VAE: rekonstruksiya 21.98 nats, KL 2.47 nats. VAE latent μ ning o'rtachasi ≈ (−0.03, 0.00), std ≈ (1.00, 0.98) — prior N(0,I) ga yaqin; AE latent diapazoni −7.9…11.4 (nomuvofiq masshtab).
- Prior'dan olingan namunalar (tashqi logistik regressiya sinfligichi, test aniqligi 0.969, haqiqiy test tasvirlarda o'rtacha ishonch 0.903):

| Namuna manbasi | o'rtacha ishonch | uchragan sinflar (≥3%) | sinf entropiyasi (maks 2.30) |
|---|---|---|---|
| VAE, z~N(0,I) | 0.662 | 9 | 2.146 |
| AE, z~N(0,I) | 0.781 | 6 | 1.688 |
| AE, z~Gauss(kodlar o'rtachasi, std) | 0.772 | 10 | 2.195 |

- β ablyatsiyasi (latent 8, 3 seed o'rtachasi): 

| β | test MSE | KL (nats) | prior namunalari ishonchi | sinf entropiyasi |
|---|---|---|---|---|
| 0 | 0.0128 | 94.3 | 0.518 | 1.745 |
| 0.1 | 0.0133 | 14.0 | 0.662 | 2.280 |
| 1 | 0.0270 | 3.27 | 0.673 | 2.285 |
| 4 | 0.0738 | 0.006 | 0.295 | 0.012 |

- Jami tajriba vaqti ≈ 40 soniya (CPU).

## Halol tahlil
- Kutilganidan farqli, **AE'ning N(0,I) dan namunalari VAE'nikidan "ishonchliroq"** (0.78 vs 0.66). Sababi: bu metrika faqat sinfligichning ishonchi — AE N(0,I) nuqtalari latent fazoning kichik markaziy qismiga tushadi va u yerda dekoder 0/6/4 kabi aniq raqamlar chiqaradi, lekin faqat 6 xil sinf (xilma-xillik past, entropiya 1.69). VAE 9 sinfni qoplaydi (2.15), lekin xira/aralash raqamlar ham chiqaradi (ishonch past). Ya'ni ishonch va xilma-xillikni birga ko'rish kerak; bitta metrika yetarli emas.
- AE ham to'g'ri prior bilan (kodlarga moslangan Gauss) VAE'dan yomon emas (10 sinf, 2.195) — lekin bu prior'ni o'qitishdan keyin qo'lda tanlash edi; VAE buni o'qitish davomida kafolatlaydi.
- β=4 da **posterior kollaps**: KL ≈ 0.006, enkoder kodni e'tiborsiz qoldiradi, dekoder o'rtacha tasvir chiqaradi (entropiya 0.012).
- Cheklov: digits 8×8 juda kichik va past sifatli; namunalar xira. Bu — MLP + kichik ma'lumotning tabiiy natijasi, xato emas. Sinfligich ishonchi sifatning qo'pol o'lchovi.

## Nima uchun bu muhim
VAE — generativ modellash, latent fazo o'rganish, anomaliyani aniqlash (rekonstruksiya + KL), va diffusion/latent-diffusion modellar (VAE kodlagichi) uchun poydevor. ELBO, KL va reparametrizatsiya hiylasi zamonaviy ehtimoliy chuqur o'rganishning umumiy tili.

## Asosiy tushunchalar
- Autoenkoder (autoencoder), latent fazo (latent space), kodlagich/dekoder.
- ELBO = E_q[log p(x|z)] − KL(q(z|x) ‖ p(z)); −ELBO — yo'qotish.
- Reparametrizatsiya hiylasi (reparameterization trick): z = μ + σ·ε.
- KL ning diagonal Gauss uchun yopiq formulasi.
- β-VAE va posterior kollaps (posterior collapse): rekonstruksiya ↔ regulyarizatsiya savdosi.

## Ertaga
Yo'nalish 3 (Amaliy loyiha yoki matematik asos): masalan, anomaliyani aniqlash loyihasi yoki Monte-Karlo baholash va dispersiya (ELBO gradienti dispersiyasi, reparametrizatsiya vs score function).
