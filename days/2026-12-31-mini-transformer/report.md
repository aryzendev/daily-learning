# 2026-12-31 — Kichik Transformer (decoder-only): attention, sababiy niqob, pozitsion kodlash

Tanlov: Deep Learning navbati. MLP, optimizator, BN/dropout, CNN, attention (12-22), LSTM va VAE o'tilgan, "Transformer" esa hali yo'q. Bugun 12-22 dagi attention'ni to'liq blokka (LayerNorm + MLP + qoldiq ulanish), sababiy niqob va pozitsion kodlash bilan birlashtirib, yil yakuni uchun kichik til modeli qurdik.

## Bugun nima qilindi
PyTorch'da decoder-only Transformer (2 qatlam, 4 bosh, d=64, ~101 ming parametr) qismlarini qo'lda yozdik: scaled dot-product attention, multi-head self-attention, pre-LN blok, sinusli/o'rganiladigan pozitsion kodlash. Model "x SEP teskari(x)" ketma-ketligida keyingi tokenni bashorat qiladi (8 ta raqamni teskari aylantirish). Attention `F.scaled_dot_product_attention` va `nn.MultiheadAttention` bilan tekshirildi, sababiylik (kelajak tokenlar o'tmishga ta'sir qilmasligi) testlandi. Pozitsion kodlash turlari (sinusli, o'rganiladigan, yo'q) 3 seed bilan solishtirildi.

## Natijalar
- Testlar: 6/6 o'tdi (attention torch SDPA bilan 1e-12 mos; MHA `nn.MultiheadAttention` bilan 1e-10 mos; sababiylik; yo'qotish kamayishi; pozitsiyasiz model yechmaydi).
- Test to'plamida (2000 yangi tasodifiy ketma-ketlik, ochko'z generatsiya), L=8, 1500 qadam, 3 seed:

| Pozitsion kodlash | to'liq mos kelish (exact) | token aniqligi | oxirgi yo'qotish (seed 0) |
|---|---|---|---|
| sinusli | 0.997 (0.995 / 0.997 / 0.999) | 0.9995 | 0.0043 |
| o'rganiladigan | 1.000 (3/3 seed) | 1.0000 | 0.0003 |
| yo'q | 0.005 (0.005 / 0.002 / 0.007) | 0.328 | 1.119 |

- Attention xaritasi: 2-qatlamning eng yaxshi boshida javobning j-tokeni "kerakli manba" x_{L−1−j} ga o'rtacha 0.637 vazn beradi (1-qatlamda 0.121) — ya'ni teskari (antidiagonal) naqsh o'rganilgan (`figures/attention_xaritalari.png`).
- Jami tajriba vaqti ≈ 120 soniya (CPU), 9 ta o'qitish.

## Halol tahlil
- **Uzunlik bo'yicha generalizatsiya yo'q:** L=8 da o'qitilgan model L=4 yoki 6 da ishlamadi (to'liq mos kelish ≈ 0, token aniqligi 0.22–0.48; chunki SEP boshqa pozitsiyada keladi va model buni ko'rmagan). Transformer "teskari aylantirish algoritmi"ni emas, shu uzunlikka mos pozitsion naqshni o'rgangan.
- Sinusli kodlash o'rganiladiganidan ozgina yomon (0.997 vs 1.000) — shu qisqa o'qitishda (1500 qadam) farq kichik, lekin takrorlanuvchan (3/3 seed). Sinusli kodlashning afzalligi (ko'rilmagan uzunlikka ekstrapolyatsiya) bu yerda tasdiqlanmadi, chunki ikkalasi ham uzunlikka generalizatsiya qilmadi.
- "Pozitsiyasiz" model token aniqligi 0.33 (tasodifiy taxmin 0.10 dan yuqori): bu to'liq nol emas. Taxminiy sabab — sababiy niqob o'zi yashirin pozitsiya signali beradi (har pozitsiya faqat o'zidan oldingilarni ko'radi), lekin buni alohida tajribada tekshirmadik; shuning uchun bu faqat gipoteza.
- Vazifa sintetik va juda oson (raqamlar 10 ta, L=8); haqiqiy til modeli uchun ma'lumot hajmi va model o'lchami bilan bog'liq masalalar bu yerda yo'q.

## Nima uchun bu muhim
Zamonaviy LLM'lar (GPT, Claude, Llama va b.) aynan shu blokning katta nusxasi: sababiy self-attention + MLP + LayerNorm + qoldiq ulanish. Niqob xatosi (kelajakni "ko'rib qo'yish") va pozitsion kodlashni unutish amaliyotda eng ko'p uchraydigan xatolardan; ularni kichik modelda tekshirish tajribasi katta modellarni debug qilishda yordam beradi.

## Asosiy tushunchalar
- Self-attention, so'rov/kalit/qiymat (query/key/value), masshtab 1/√d_k
- Ko'p boshli e'tibor (multi-head attention)
- Sababiy niqob (causal mask), avtoregressiv generatsiya, ochko'z dekodlash (greedy decoding)
- Pozitsion kodlash (positional encoding): sinusli va o'rganiladigan
- Pre-LN blok, qoldiq ulanish (residual connection), LayerNorm
- O'rgatuvchi majburlash (teacher forcing): kirish — haqiqiy oldingi tokenlar

## Ertaga
Yo'nalish 3 (amaliy loyiha yoki matematik asos): masalan, kichik end-to-end loyiha yoki Transformer ortidagi matematika (LayerNorm/softmax gradientlari, ehtimollik kalibrlash).
