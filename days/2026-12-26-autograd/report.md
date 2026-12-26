# 2026-12-26 — Avtomatik differensiallash (autograd) noldan

## Bugun nima qilindi
Yo'nalish 3 (matematik asos) navbatda edi. Oldingi matematik kunlar (bias-variance, MLE/MAP, SVD/PCA, axborot nazariyasi) yo'qotish funksiyalari va tahlilni berdi; 12-10 dagi MLP'da esa gradientlar qo'lda chiqarilgan edi. Bugun "gradientni kim hisoblaydi?" savoliga javob: zanjir qoidasi (chain rule) asosidagi teskari rejimli avtomatik differensiallash (reverse-mode autodiff) NumPy'da noldan yozildi — 13 ta amal (+, ×, matmul, exp, log, tanh, relu, sigmoid, sum, mean, logsumexp, broadcasting va h.k.), topologik tartibda `backward()`. Ustiga MLP qurilib, make_moons'da o'qitildi va natijalar torch.autograd bilan solishtirildi.

## Natijalar
- Har bir amal gradienti torch bilan: maksimal farq **1.1e-16** (13 ta amal).
- Sonli (markaziy ayirma) gradient bilan: eng yaxshi eps = 1e-6 da xato **5.3e-11**; eps kichraysa yaxlitlash xatosi, kattalashsa kesish xatosi o'sadi (U-egri, figures/sonli_gradient_eps.png).
- MLP (2-16-16-2, tanh, SGD lr=0.3, 300 epoxa, ~0.4 s): loss 0.751 → **0.0813**; torch bilan bir xil boshlang'ich va bir xil qadamlarda loss egri chiziqlari farqi maks. **2.2e-16**, parametrlar farqi **6.7e-16**.
- Aniqlik: train 0.981, test **0.950** (make_moons, noise=0.2, 420/180 bo'linish).
- Testlar: 6 ta, hammasi o'tdi.

Halol eslatma: test faylidagi kichik MLP (12 neyron, 1 qatlam, 200 epoxa) aniqligi 0.84 chiqdi va 0.93 chegarasidan o'tmadi; sabab model/epoxa kamligi edi (autograd xatosi emas — gradientlar torch bilan mos). Testda arxitektura 2-16-16-2 va 300 epoxaga o'zgartirildi.

## Nima uchun bu muhim
PyTorch/JAX'ning yadrosi shu: gradientni qo'lda chiqarmasdan istalgan hisoblash grafigini o'qitish mumkin. Gradient tekshiruvi (gradient check), "grad nega None?", gradientlar yig'ilishi, broadcasting xatolari kabi real xatolarni tushunish uchun kerak.

## Asosiy tushunchalar
- Hisoblash grafigi (computational graph) va topologik tartib
- Zanjir qoidasi: lokal hosila × kelayotgan gradient
- Gradientlar yig'iladi (bir tugun ko'p joyda ishlatilsa hosilalar qo'shiladi)
- Broadcasting'ning teskarisi — yig'ish (unbroadcast)
- Matmul gradienti: dA = dC·Bᵀ, dB = Aᵀ·dC
- Barqaror logsumexp, hosilasi — softmax
- Sonli gradient: kesish va yaxlitlash xatolari kelishuvi

## Ertaga
Yo'nalish 1: Klassik ML — SVM (margin, hinge loss, subgradient tushish noldan, sklearn SVC bilan solishtirish).
