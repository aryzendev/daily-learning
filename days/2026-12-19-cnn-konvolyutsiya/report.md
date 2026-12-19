# 2026-12-19 — Konvolyutsion neyron tarmoq (CNN) noldan

**Tanlov asosi:** Deep Learning yo'nalishi navbatda. MLP, optimizatorlar va dropout/BN o'tilgan, shuning uchun tabiiy keyingi qadam — tasvir uchun mo'ljallangan CNN: konvolyutsiya va pooling qatlamlarining forward/backward'ini o'zimiz yozamiz.

## Bugun nima qilindi
NumPy'da `Conv2d` (padding bilan), `MaxPool2d`, `ReLU`, `Flatten`, `Linear`, softmax-kross-entropiya va `Adam` noldan yozildi. Backward `einsum` va yadro pozitsiyalari bo'yicha sikl bilan hisoblanadi. Barcha gradientlar PyTorch autograd bilan 1e-9 aniqlikda tekshirildi. 8x8 `digits` ma'lumotida CNN (1898 parametr) MLP (7510 parametr) bilan solishtirildi, so'ng ikkalasi siljitilgan rasmlarda sinaldi.

## Natijalar
| Model | Parametrlar | Test aniqligi |
|---|---|---|
| CNN (2 conv + 2 pool + Linear) | 1 898 | 97.04% |
| MLP (64-100-10) | 7 510 | 98.70% |

Siljitilgan test rasmlar (o'qitishda siljish yo'q):
| Siljish | CNN | MLP |
|---|---|---|
| 0 px | 97.0% | 98.7% |
| 1 px | 56.1% | 46.3% |
| 2 px | 29.4% | 10.6% |

- Noldan yozilgan forward torch `conv2d` bilan 1e-10 ichida mos; backward (dx, dW, db) va butun tarmoq gradienti torch autograd bilan 1e-9 ichida mos; loss farqi < 1e-10.
- O'qitish ~16 soniya (ikkala model, 25 epoxa), CPU.

## Halol izoh
CNN bu kichik 8x8 ma'lumotda MLP'dan **yaxshiroq bo'lmadi** (97.0% vs 98.7%). Sabab: rasmlar juda kichik, markazlashtirilgan va 2 marta pooling'dan so'ng fazoviy ma'lumot qolmaydi; MLP esa 4 baravar ko'p parametrga ega. CNN'ning afzalligi — kam parametr (4 baravar kam) va siljishga nisbatan chidamlilik: siljitilganda ikkalasi ham keskin pasaydi, lekin CNN nisbatan kamroq (1 px: 56% vs 46%; 2 px: 29% vs 11%). Bu to'liq siljish-invariantlik emas; buning uchun ma'lumot kengaytirish (augmentation) yoki chuqurroq tarmoq kerak. Natija bitta seed uchun, shuning uchun farqlarni qat'iy xulosa emas, yo'nalish sifatida o'qing.

## Nima uchun bu muhim
CNN — tasvir, video, audio spektrogramma va hatto matn bilan ishlaydigan ko'plab tizimlarning asosi. Konvolyutsiya backward'ini tushunish transfer learning, segmentatsiya va detektsiya modellarini sozlashda zarur.

## Asosiy tushunchalar
- Konvolyutsiya: bir xil yadro (og'irliklar bilan) butun rasm bo'ylab siljiydi — parametrlarni ulashish (weight sharing)
- Lokal qabul maydoni (receptive field), padding, stride, chiqish o'lchami
- Max-pooling: faqat maksimal element orqali gradient o'tadi
- Konvolyutsiya backward'i: dW = patch'lar bilan dout korrelyatsiyasi, dx = dout bilan yadroning "teskari" korrelyatsiyasi
- Feature map, filtr, parametrlar soni hisobi

## Ertaga
Yo'nalish 3 (amaliy loyiha yoki matematik asos): masalan, chiziqli algebra va SVD/PCA intuitsiyasi yoki end-to-end loyiha.
