# 2026-12-18 — k-means klasterlash (noldan)

> **Mavzu tanlovi:** navbat 1-yo'nalishda (Klassik ML). Chiziqli/logistik regressiya va daraxtlar o'tilgan edi, ularning hammasi *nazoratli (supervised)* o'qitish. Bugun birinchi *nazoratsiz (unsupervised)* algoritm — k-means — ko'riladi; u ertangi PCA va keyingi mavzularga poydevor.

## Bugun nima qilindi
NumPy'da k-means (Lloyd algoritmi), k-means++ boshlang'ich tanlovi va silhouette koeffitsiyenti noldan yozildi. Natija scikit-learn bilan solishtirildi. Tasodifiy va k-means++ boshlanishlar 100 marta takrorlab taqqoslandi, k ni tanlash uchun tirsak (elbow) va silhouette usullari ishlatildi. Oxirida k-means'ning cheklovi — oy shaklidagi ma'lumotda xatosi — ochiq ko'rsatildi.

## Natijalar
| Ko'rsatkich | Noldan | scikit-learn |
|---|---|---|
| Inertia (4 klaster, 600 nuqta) | 986.298 | 986.298 |
| Silhouette | 0.8301 | 0.8301 |
| ARI (ikki bo'linish o'rtasida) | 1.0000 | |
| ARI (haqiqiy guruhlar bilan) | 1.0000 | |

- 100 ta bitta-urinish (n_init=1): tasodifiy boshlanishda o'rtacha inertia **4076**, eng yomoni 27333; yaxshi yechim (≤1.01×min) ulushi **0.51**. k-means++ da o'rtacha **1226**, eng yomoni 5058, yaxshi yechim ulushi **0.94**.
- Silhouette bo'yicha k: 2→0.593, 3→0.771, **4→0.830**, 5→0.707 … Eng yaxshi k=4 (haqiqiy son bilan mos).
- Oy shakli (make_moons): ARI = **0.274** — k-means bu shaklni topa olmaydi (kutilgan cheklov).
- Testlar: 7/7 o'tdi. Ishga tushirish vaqti ~2 soniya.

## Nima uchun bu muhim
Mijozlarni segmentlash, tasvir ranglarini kvantlash, vektorli qidiruvda (IVF indekslari) kodkitob qurish, ma'lumotni dastlabki o'rganish (EDA) va g'oyaviy "pseudo-label" olishda k-means ishlatiladi. Boshlang'ich tanlov va k ni baholash — amaliyotda eng ko'p xato qilinadigan joylar.

## Asosiy tushunchalar
- Inertia (WCSS) = Σ ||x − markaz||² — k-means minimallashtiradigan yo'qotish
- Lloyd: tayinlash ↔ markazni o'rtachaga yangilash; inertia hech qachon oshmaydi, lekin faqat *lokal* minimumga yetadi
- k-means++ va n_init — lokal minimumdan himoya
- Tirsak va silhouette — k ni tanlash; ARI — ikki bo'linishni taqqoslash
- Cheklov: sferik, taxminan teng o'lchamli klasterlar faraz qilinadi

## Ertaga
2-yo'nalish (Deep Learning): masalan, aktivatsiya funksiyalari va vanishing gradient yoki oddiy CNN konvolutsiyasi NumPy'da noldan.
