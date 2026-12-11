# 2026-12-11 — Bias-variance dekompozitsiyasi

Tanlov asosi: Yo'nalish 3 (matematik asos) navbati keldi. Kechagi MLP va avvalgi Ridge mavzulari "model nega overfit bo'ladi va regulyarizatsiya nima uchun ishlaydi" degan savolga javobsiz qoldirgan edi — bias-variance aynan shu savolning matematikasi.

## Bugun nima qilindi
Haqiqiy funksiya `f(x)=sin(2πx)` va shovqin `σ=0.3` dan 300 ta mustaqil o'quv to'plami (har biri 25 nuqta) olindi. Har birida 1..12 darajali polinom (Legendre bazisida, NumPy bilan noldan yozilgan Ridge) o'qitildi. Test nuqtalarida bashoratlarning o'rtachasidan bias², tarqoqligidan variance hisoblandi va `bias² + variance + σ²` haqiqiy test MSE bilan solishtirildi. Keyin 12-darajali modelda Ridge `λ` ning variance'ni qanday bostirishi ko'rsatildi.

## Natijalar
| daraja | bias² | variance | bias²+var+σ² | test MSE |
|---|---|---|---|---|
| 1 | 0.1997 | 0.0068 | 0.2965 | 0.2958 |
| 3 | 0.0047 | 0.0143 | 0.1090 | 0.1088 |
| 6 | 0.0001 | 0.0282 | 0.1182 | 0.1177 |
| 12 | 0.0003 | 0.4615 | 0.5518 | 0.5544 |

- Dekompozitsiya yig'indisi test MSE dan har darajada ≤ 0.003 ga farq qiladi — formula tajribada tasdiqlandi.
- Eng yaxshi daraja = 3 (test MSE 0.1088, nazariy minimum σ²=0.09 ga yaqin).
- Daraja=12, Ridge: λ=1e-6 → test MSE 0.501; λ=1 → 0.125 (variance 0.41 → 0.022); λ=10 → 0.290 (bias² ortib ketdi: underfit).
- Noldan yozilgan Ridge va scikit-learn `Ridge`: maksimal farq 7.8e-16.
- Testlar: 6/6 o'tdi. Ishga tushish ~4 soniya (CPU).

Halol eslatmalar: (1) Dastlab x ni sof tasodifiy U(0,1) dan olganimda yuqori darajalarda variance 10⁵ gacha portladi (nuqtalar orasidagi bo'shliqlarda Runge effekti, plyus Vandermonde bazisi yomon shartlangan edi). Shuning uchun Legendre bazisi va stratifikatsiyalangan x ishlatildi — bu ma'lumot generatoriga qo'yilgan ongli cheklov, tabiiy holat emas. (2) 1- va 2-daraja bias'i bir xil: sin(2πx) ning siljitilgan shkaladagi toq simmetriyasi tufayli juft had qo'shilishi yordam bermaydi. (3) Bias² bahosi variance/R miqdorida yuqoriga siljigan (R=300), shuning uchun juda kichik bias qiymatlari (~1e-4) shovqinga yaqin.

## Nima uchun bu muhim
Real loyihada "model murakkabligini oshirsam nima bo'ladi?" degan savolga bu asos javob beradi: nega ko'proq ma'lumot variance'ni kamaytiradi, nega regulyarizatsiya, ansambllar (random forest) va erta to'xtatish (early stopping) ishlaydi, va xatoni qaysi manbaga (bias yoki variance) qarab tuzatish kerakligini tashxis qilish.

## Asosiy tushunchalar
- Bias (siljish), variance (tarqoqlik), qaytarilmas shovqin (irreducible noise)
- Yig'indi: E[(y−f̂)²] = bias² + variance + σ²
- Kelishuv (trade-off): murakkablik ↑ → bias ↓, variance ↑
- Ridge λ ↑ → variance ↓, bias ↑
- Sonli barqarorlik: ortogonal bazis, yomon shartlangan matritsa

## Ertaga
Yo'nalish 1 (Klassik ML): logistik regressiya — NumPy'da noldan, kross-entropiya va gradient bilan; bugungi regulyarizatsiya g'oyasi bilan.
