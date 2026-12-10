# 2026-12-10 — MLP va backpropagation noldan

**Tanlov sababi:** bugun Deep Learning yo'nalishi boshlandi. Barcha keyingi mavzular (optimizatorlar, dropout, CNN) backpropagation'ga tayanadi, shuning uchun uni avval NumPy'da noldan yozib, PyTorch autograd bilan tekshirdik.

## Bugun nima qilindi
NumPy'da ikki qatlamli MLP (64→32→10, ReLU, softmax + kross-entropiya) yozildi va qo'lda chiqarilgan gradientlar bilan mini-batch SGD orqali `load_digits` ustida o'qitildi. Gradientlar PyTorch autograd va sonli farq (finite difference) bilan tekshirildi. Xuddi shu arxitektura PyTorch va scikit-learn `MLPClassifier` da ham o'qitildi.

## Natijalar
| Model | Test aniqligi | Yakuniy train yo'qotish |
|---|---|---|
| NumPy (noldan) | 0.9667 | 0.0154 |
| PyTorch (SGD) | 0.9711 | 0.0194 |
| sklearn MLPClassifier | 0.9689 | — |

- Gradient farqi (NumPy vs autograd, float64): ~1e-17 (mashina aniqligi darajasida).
- NumPy o'qitish vaqti: ~0.2 soniya. Testlar: 6 ta, hammasi o'tdi.
- Eslatma: farqlar (0.967 / 0.971 / 0.969) ~ 5 ta test namunasiga teng — statistik jihatdan ahamiyatsiz; initsializatsiya va batch tartibi har xil.
- sklearn 60 epoxada konvergensiya haqida ogohlantirish berdi (sgd, lr=0.1); bu natijaga jiddiy ta'sir qilmadi.

## Nima uchun bu muhim
Backpropagation — barcha neyron tarmoqlarning yuragi. Autograd "sehr" emasligini tushunish xatolarni topishda (yo'qolgan/portlagan gradient, noto'g'ri shakl) va yangi qatlam yozishda kerak bo'ladi. Gradient tekshiruvi (gradient checking) — maxsus qatlam yozganda amaliy usul.

## Asosiy tushunchalar
- To'g'ri o'tish (forward) va orqaga o'tish (backward), zanjir qoidasi
- Softmax + kross-entropiya gradienti: `(p − onehot)/n`
- ReLU hosilasi, He initsializatsiyasi
- Mini-batch SGD, o'rganish tezligi (learning rate) ta'siri
- Gradientni sonli farq va autograd bilan tekshirish

## Ertaga
Navbat 3-yo'nalishda: matematik asos — bugungi gradientlarning ortidagi zanjir qoidasi va yo'qotish funksiyalari, yoki bias-variance. Optimizatorlar (SGD, momentum, Adam) Deep Learning navbatida keladi.
