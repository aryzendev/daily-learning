# 2026-12-16 — Dropout va Batch Normalization

**Tanlov asosi:** navbat 2-yo'nalishda (Deep Learning). MLP+backprop (12-10) va optimizatorlar (12-13) o'tilgan; keyingi mantiqiy qadam — o'qitishni barqarorlashtiruvchi va overfitting'ni kamaytiruvchi ikkita asosiy qatlam: batch normalization va dropout.

## Bugun nima qilindi
`Linear`, `ReLU`, `Dropout` (inverted) va `BatchNorm1d` qatlamlari NumPy'da forward va qo'lda yozilgan backward bilan yaratildi. BN `torch.nn.BatchNorm1d` bilan (forward train/eval, yugurma statistikalar, backward gradientlari) 1e-10 aniqlikda mos keldi. Keyin sklearn `digits` ning atigi 300 ta train namunasida (overfitting sharoiti) 64-256-256-10 MLP to'rt xil sozlamada o'qitildi: oddiy, dropout, BN, BN+dropout (3 seed). Qo'shimcha: LR sezgirligi va dropout ehtimoli p tanlovi.

## Natijalar
| Sozlama (100 epoxa, Adam 1e-3, 3 seed) | Test aniqligi (o'rtacha ± std) | Yakuniy test loss | Yakuniy train loss |
|---|---|---|---|
| Oddiy | 0.9475 ± 0.0089 | 0.186 | 0.0003 |
| Dropout 0.3 | 0.9528 ± 0.0089 | 0.187 | 0.0001 |
| BatchNorm | 0.9528 ± 0.0054 | 0.158 | 0.0004 |
| BN + Dropout 0.3 | 0.9572 ± 0.0088 | 0.147 | 0.0004 |

- LR sezgirligi (SGD+momentum 0.9, 1000 namuna, 30 epoxa, test aniqligi): lr=0.3 da oddiy tarmoq 0.102 (butunlay buzildi), BN li tarmoq 0.969; lr=0.03 da 0.969 va 0.976; lr=1.0 da ikkalasi ham buzildi (0.100 va 0.205).
- Dropout p (3 seed): p=0 → 0.947, 0.1 → 0.950, 0.3 → 0.953, 0.5 → 0.951, 0.7 → 0.944, 0.9 → 0.385 (underfitting).
- Testlar: 8 ta, hammasi o'tdi (BN/torch mosligi, sonli gradient tekshiruvi va h.k.). Tajribalar ~94 soniya.

**Halol izohlar:**
1. Birinchi urinishda test loss ~1e5 chiqdi. Sabab: 300 namunalik train'da ba'zi piksellar doimiy 0 bo'lib, standartlashtirishda std≈0 ga bo'linib, test'da qiymatlar portladi. Std'ga pastki chegara (0.5) qo'yildi. Bu amaliy dars: kichik train'da standartlashtirish ehtiyotkorlik talab qiladi.
2. Aniqlik farqlari (0.947–0.957) seed'lar orasidagi std (~0.009) bilan bir xil tartibda — yaxshilanish izchil, lekin statistik jihatdan qat'iy emas (test to'plami ~1500 namuna, 3 seed). Test loss'dagi farq (0.186 → 0.147) va LR sezgirligidagi farq ishonchliroq signal.
3. Dropout test loss'ni kamaytirmadi (0.187 vs 0.186); faqat BN va BN+dropout kamaytirdi. Dropout ning foydasi bu kichik masalada kichik.

## Nima uchun bu muhim
BN deyarli har bir CNN/MLP'da o'qitishni tezlashtiradi va katta LR'ga yo'l ochadi; dropout esa kichik ma'lumotli masalalarda regulyarizatsiya vositasi. Eng ko'p uchraydigan amaliy xato — `model.eval()` ni unutish (BN va dropout test vaqtida boshqacha ishlaydi) — shu yerda aniq ko'rsatildi.

## Asosiy tushunchalar
- Ichki statistikani normallashtirish: batch o'rtacha/dispersiyasi, o'rgatiladigan γ va β
- Yugurma (running) statistikalar va train/eval rejimi farqi
- Teskari (inverted) dropout: 1/(1−p) bilan masshtablash
- BN backward: o'rtacha va dispersiya ham x ga bog'liq (zanjir qoidasi)
- Regulyarizatsiya (regularization) va overfitting

## Ertaga
Navbat 3-yo'nalishda (amaliy loyiha yoki matematik asos): masalan, ehtimollik va maksimal ehtimollik (MLE) orqali yo'qotish funksiyalarining kelib chiqishi yoki kichik end-to-end loyiha.
