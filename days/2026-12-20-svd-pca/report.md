# 2026-12-20 — SVD va PCA: chiziqli algebra asosi

**Tanlov asosi:** navbat 3-yo'nalishda (matematik asos). Bias-variance va MLE/MAP o'tilgan; endi chiziqli algebra poydevori — SVD. U PCA, past rangli yaqinlashuv (low-rank), pseudo-teskari matritsa va keyingi kunlarda embeddinglar/LoRA'ni tushunish uchun kerak.

## Bugun nima qilindi
`sklearn.datasets.load_digits` (1797×64) ustida SVD'ni ikki usulda noldan yozdik: AᵀA ning xos vektorlari orqali va quvvat usuli (power iteration) + deflyatsiya orqali. Eckart–Young teoremasini (eng yaxshi rank-k yaqinlashuv xatosi = sqrt(qolgan σ² yig'indisi)) tajribada tasdiqladik. PCA'ni markazlashtirilgan ma'lumotning SVD'si sifatida qurib, scikit-learn bilan solishtirdik va PCA + logistik regressiya aniqligini o'lchadik.

## Natijalar
- SVD qayta tiklash xatosi: 2.9e-11; singulyar qiymatlar numpy bilan farqi: 1.8e-11.
- Quvvat usuli top-5 σ: 2193.119, 566.997, 542.005, 504.152, 425.593 — numpy bilan 3 kasrgacha bir xil.
- Eckart–Young: rank 10 da xato 760.118, nazariy 760.118 (barcha k uchun mos).
- PCA dispersiya nisbati: [0.1489, 0.1362], sklearn bilan bir xil; komponentlar farqi 3e-15.
- 95% dispersiya uchun 29 ta komponent (64 tadan).
- Test aniqligi (LogReg): 64 o'lcham 0.9611; PCA k=2: 0.5852, k=5: 0.8500, k=10: 0.9389, k=20: 0.9481, k=30: 0.9593.
- Testlar: 7 ta, hammasi o'tdi. Ishga tushirish ~3 soniya.

**Halol eslatma:** birinchi versiyada rank chegarasi 1e-10 edi va 62-singulyar qiymat (2e-6, aslida ~1e-14 bo'lishi kerak) rank'ga kirib ketdi: AᵀA ni hisoblash shartlanganlikni kvadratga ko'taradi va aniqlik ~√ε ga tushadi. Chegarani 1e-8 ga o'zgartirdik. Haqiqiy rank 61 (ba'zi piksellar doim 0). Amalda `np.linalg.svd` ishlatiladi — u bu muammoga ega emas.

## Nima uchun bu muhim
O'lchamni kamaytirish, shovqinni olib tashlash, rasm/matritsani siqish, tavsiya tizimlari (matritsa faktorizatsiyasi), LoRA, embedding tahlili va eng kichik kvadratlar — hammasi SVD'ga tayanadi.

## Asosiy tushunchalar
- SVD: A = U·diag(σ)·Vᵀ; σ — singulyar qiymatlar (singular values)
- Eckart–Young: eng yaxshi rank-k yaqinlashuv — dastlabki k ta σ ni saqlash
- PCA = markazlashtirilgan ma'lumotning SVD'si; dispersiya = σ²/(n−1)
- Pseudo-teskari matritsa va eng kichik kvadratlar
- Raqamli barqarorlik: AᵀA orqali SVD aniqlikni yo'qotadi

## Ertaga
Yo'nalish 1 (Klassik ML): masalan, SVM yoki naive Bayes noldan.
