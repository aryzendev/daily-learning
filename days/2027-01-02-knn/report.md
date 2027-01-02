# 2027-01-02 — k-NN va KD-daraxt

**Nega bu mavzu:** yo'nalish 1 (Klassik ML) navbatda; chiziqli modellar, daraxtlar, k-means, SVM, Naive Bayes o'tildi, lekin eng oddiy "parametrsiz" usul — k-NN — hali yo'q. U shkala, masofa va o'lchov la'natini ko'rsatishning eng yaxshi vositasi.

## Bugun nima qilindi
k-NN klassifikatorini NumPy'da noldan yozdim (Evklid, Manhattan, kosinus masofalari; bir xil va masofaga teskari proporsional ovoz). Shuningdek KD-daraxt (eng keng o'lchov bo'yicha bo'lish, kesib tashlash bilan qidiruv) yozildi. Natijalar scikit-learn bilan solishtirildi va uchta hodisa tajribada o'rganildi: shkalaning ta'siri, k ning bias-variance roli, o'lchov la'nati.

## Natijalar
- **sklearn bilan mosligi:** wine'da barcha (k, vaznlash) juftlari uchun bashoratlar bir xil, ehtimollar farqi < 1e-9; masofalar scipy `cdist` bilan 1e-9 dan yaxshi mos; KD-daraxt natijasi sklearn KDTree bilan bir xil.
- **Wine (178 namuna):** 5-fold CV bilan k=6 tanlandi, CV aniqligi 0.968. Test: noldan 0.963 = sklearn 0.963. **Standartlashtirishsiz** test aniqligi atigi **0.648** (CV eng yaxshi 0.750) — prolin (~1000) boshqa belgilarni bosib ketadi.
- **Moons (shovqin 0.35):** k=1 train 1.000/test 0.892; k=15 train 0.922/test 0.900; k=100 train 0.783/test 0.833. Eslatma: k=1 va k=15 test farqi kichik (0.008, 120 ta test namunasida ~1 ta xato) — bu statistik jihatdan ahamiyatsiz; aniq ko'rinadigani — k=100 da underfitting.
- **O'lchov la'nati** (2 foydali + shovqin belgilar, 5-NN CV): d=2: 0.933, d=10: 0.860, d=50: 0.685, d=200: 0.622. Nisbiy kontrast (maks−min)/min: 52.7 → 2.2 → 0.62 → 0.26.
- **KD-daraxt** (N=5000, k=5): ko'rilgan masofalar ulushi d=2: 0.7%, d=5: 8.2%, d=8: 47.9%, d=12: 93.8%, d=20: 100% — ya'ni d≈10+ da daraxt brute-force'dan foyda bermaydi.
- **Digits (test, k=3):** Evklid 0.9852 (sklearn bilan bir xil), kosinus+vazn 0.9889. Farqlar 1–2 namuna, ya'ni ahamiyatsiz.
- **Testlar:** 6/6 o'tdi. Butun run.py ~10 soniya.

## Nima uchun bu muhim
k-NN — kuchli baseline va embedding'lar bilan o'xshashlik qidiruvi (tavsiya tizimlari, RAG, vektor bazalar) asosi. Shkala va o'lchov la'nati bilimi har qanday masofaga asoslangan usul (k-means, SVM-RBF, klasterlash) uchun kerak; yuqori o'lchovda aniq qidiruv o'rniga taxminiy (ANN) usullar ishlatilishining sababi shu.

## Asosiy tushunchalar
- Dangasa o'rganish (lazy learning): fit paytida hech narsa o'rganilmaydi, hisob predict'da
- k — murakkablik tugmasi: kichik k = yuqori dispersiya, katta k = yuqori bias
- Masofa tanlovi va shkala (standartlashtirish majburiy)
- Vaznli ovoz, kosinus masofa
- KD-daraxt va kesib tashlash (pruning); o'lchov la'nati (curse of dimensionality)

## Ertaga
Yo'nalish 2 (Deep Learning): masalan, autoencoder/GAN yoki transfer learning — embedding fazosida k-NN bilan bog'lash mumkin.
