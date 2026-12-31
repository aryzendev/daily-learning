<div class="cover" markdown="1">

# Kichik Transformer noldan

**Sana:** 2026-12-31 · **Daraja:** o'rta–ilg'or · **O'qish vaqti:** ~55 daqiqa

Deep Learning, ketma-ketliklar · PyTorch · sintetik vazifa (teskari aylantirish)

</div>

## 1. Kirish

Matn, kod, musiqa, DNK — hammasi **ketma-ketlik**. Til modeli oldingi tokenlarga qarab keyingi tokenni bashorat qiladi ("Bugun havo juda ..." → "issiq"). Avval RNN/LSTM ishlatilgan, ular ketma-ketlikni bitta-bitta o'qiydi. **Transformer** esa har pozitsiyaga *boshqa barcha pozitsiyalarga bir yo'la qarash* imkonini beradi (attention). Bugungi ChatGPT, Claude, Llama kabi katta modellar aynan shu g'oyaning kattalashtirilgan ko'rinishi.

Biz kichik, tekshirish oson vazifa tanlaymiz: `5 2 1 6 3 7 7 9 | 9 7 7 3 6 1 2 5` — "|" dan keyin kirishning teskarisini chiqarish. Bu vazifa pozitsiyani *bilishni* talab qiladi, shuning uchun pozitsion kodlashning nega kerakligini ochiq ko'rsatadi.

## 2. Intuitsiya

- **Attention** — har token "kimga e'tibor qaratay?" deb so'raydi. U savol (query) beradi, boshqa tokenlar kalit (key) bilan javob beradi; mos kelganlarning qiymati (value) aralashtirib olinadi.
- **Ko'p bosh** — bir nechta mustaqil "e'tibor ko'zi": biri o'tgan tokenga, biri raqam turiga, biri pozitsiyaga qaraydi.
- **Sababiy niqob** — til modelida i-token kelajakni ko'rmasligi kerak, aks holda javobni "ko'chirib" oladi. Shuning uchun j > i qismlarga e'tibor taqiqlanadi.
- **Pozitsion kodlash** — attention o'zi tartibni bilmaydi (tokenlar to'plamiga qaraydi). Tartibni biz tokenga qo'shimcha vektor sifatida qo'shamiz.
- **Qoldiq ulanish va LayerNorm** — chuqur tarmoqni barqaror o'qitadi. **MLP** — har pozitsiyada alohida "o'ylash".

## 3. Matematika

![Formulalar](figures/formula.png)

Belgilar: Q, K, V — so'rov, kalit, qiymat matritsalari (T×d_k); d_k — bosh o'lchami; M — niqob (ruxsat etilmagan joyga −∞); p — pozitsiya; i — o'lcham indeksi; d — model o'lchami.

**Kichik hisob:** d_k=4 bo'lsa masshtab 1/√4 = 0.5. Bitta so'rov uchun ballar (QKᵀ) = [2, 0, 0] bo'lsa, masshtabdan keyin [1, 0, 0]; softmax = [e, 1, 1]/(e+2) ≈ [0.576, 0.212, 0.212]. Masshtabsiz ballar [2,0,0] bo'lsa [0.787, 0.106, 0.106] — d_k katta bo'lganda ballar kattalashib softmax "qotib qoladi" (gradient yo'qoladi); √d_k shuni oldini oladi.

**Ko'p bosh:** d o'lchamni h bo'lakka bo'lamiz (d/h dan), har bo'lakda alohida attention, natijalar yopishtiriladi va chiqish chiziqli qatlamidan o'tadi.

**Pre-LN blok:** x ← x + MHA(LN(x)); x ← x + MLP(LN(x)); MLP = Linear(d→4d) → GELU → Linear(4d→d).

**Yo'qotish:** keyingi-token kross-entropiyasi, bizda faqat javob qismida (12-23 kuni o'tilgan kross-entropiya).

## 4. Bosqichma-bosqich kod

Barcha kod `src/transformer.py` da.

**1) Ma'lumot.** Har batch yangi tasodifiy (online), shuning uchun yodlab olish mumkin emas:
```python
x = torch.randint(0, 10, (n, L), generator=gen)
tok = torch.cat([x, torch.full((n, 1), SEP), x.flip(1)], dim=1)
```

**2) Attention.** Ballar → niqob → softmax → qiymatlar:
```python
scores = q @ k.transpose(-2, -1) / math.sqrt(dk)
scores = scores.masked_fill(~mask, float("-inf"))
w = torch.softmax(scores, dim=-1)
return w @ v, w
```

**3) Sababiy niqob:** `torch.tril(torch.ones(T, T, dtype=torch.bool))` — i-qator faqat j ≤ i ni ko'radi.

**4) Ko'p bosh.** Bitta chiziqli qatlam Q, K, V ni birga beradi, so'ng `(B,T,d) → (B,h,T,d/h)` ga o'zgartiramiz:
```python
q, k, v = self.qkv(x).chunk(3, dim=-1)
sp = lambda t: t.view(B, T, self.h, d // self.h).transpose(1, 2)
o, w = attention(sp(q), sp(k), sp(v), mask)
return self.out(o.transpose(1, 2).reshape(B, T, d))
```

**5) Blok:** `x = x + self.att(self.ln1(x), mask); return x + self.mlp(self.ln2(x))`.

**6) Model:** embedding·√d + pozitsion kodlash → bloklar → LayerNorm → chiziqli "bosh" (vocab o'lchamiga).

**7) Yo'qotish va siljish.** Kirish `tok[:, :-1]`, nishon `tok[:, 1:]`; javob qismi uchun `logits[:, L:]` (SEP'dan keyingi bashoratlar).

**8) O'qitish:** AdamW, lr=2e-3, OneCycle jadvali, gradient kesish (1.0), 1500 qadam, batch 128.

**9) Generatsiya:** har qadamda oxirgi pozitsiya logitidan `argmax` olib ketma-ketlikka qo'shamiz (ochko'z dekodlash).

## 5. Natijalar va grafiklar

![O'qitish egri chizig'i](figures/oqitish_egri.png)

Sinusli va o'rganiladigan kodlashda yo'qotish ~0 ga tushadi. Pozitsiyasiz model ~1.1 da to'xtaydi (tasodifiy taxmin ln10 ≈ 2.30 dan yaxshiroq, lekin yechmaydi).

![Aniqlik](figures/aniqlik.png)

3 seed o'rtachasi: sinusli 0.997, o'rganiladigan 1.000, pozitsiyasiz 0.005 (to'liq mos kelish). Pozitsiyasiz modelning token aniqligi 0.33 — tasodifiydan (0.10) yuqori; taxminimizcha, sababiy niqob yashirin pozitsiya ma'lumoti beradi (bu gipoteza, tekshirilmagan).

![Pozitsion kodlash](figures/pozitsion_kodlash.png)

Har pozitsiya (ustun) o'ziga xos sinus/kosinus "barmoq izi" oladi: past o'lchamlar tez, yuqorilari sekin o'zgaradi.

![Attention xaritalari](figures/attention_xaritalari.png)

1-qatlam boshlari asosan aniq pozitsiyalarga qaraydi (vertikal chiziqlar), 2-qatlam boshlarida **antidiagonal** naqsh bor: javobning j-tokeni kirishning (L−1−j)-tokeniga qaraydi. Eng yaxshi boshda bu pozitsiyaga o'rtacha 0.637 vazn tushadi (1-qatlamda 0.121). Bu — modelning teskari aylantirishni qanday amalga oshirishining ko'rinadigan izi.

**Cheklov:** L=8 da o'qitilgan model L=4 yoki 6 ga o'tmaydi (to'liq mos kelish ≈ 0). Model umumiy algoritmni emas, shu uzunlik uchun naqshni o'rgandi.

## 6. Ko'p uchraydigan xatolar

1. **Niqobni unutish** — model kelajakni ko'rib "alday"di: o'qitishda yo'qotish ajoyib, generatsiyada axlat. Test: kelajak tokenlarni o'zgartirib, oldingi chiqishlar o'zgarmasligini tekshiring (`test_sababiylik...`).
2. **Pozitsion kodlashni unutish** — attention tartibga befarq; bu vazifa yechilmaydi.
3. **Niqob konvensiyasi chalkashligi** — bizda `True` = ruxsat; `nn.MultiheadAttention`da `True` = taqiqlangan.
4. **Masshtab 1/√d_k ni tashlab ketish** — softmax to'yinib, o'qitish sekinlashadi.
5. **Siljishni adashtirish** — kirish `[:-1]`, nishon `[1:]`. Bir pozitsiyaga siljitish xatosi yo'qotishni "juda yaxshi" qilib ko'rsatishi mumkin.
6. **Yo'qotishni butun ketma-ketlikda hisoblash** — bu yerda kirish qismi tasodifiy (bashorat qilib bo'lmaydi), shu sababli faqat javob qismi hisoblandi.
7. **Ma'lumot sizishi (data leakage)** — test va o'qitish ketma-ketliklari ustma-ust tushmasin; bizda o'qitish `seed+1000`, test `12345` generatoridan, fazo 10⁸ ta ketma-ketlik.

## 7. Intervyu savollari

1. **Nega QKᵀ ni √d_k ga bo'lamiz?** d_k katta bo'lganda skalyar ko'paytma dispersiyasi d_k ga proporsional o'sadi, softmax to'yinadi, gradientlar yo'qoladi. Bo'lish dispersiyani ~1 da ushlaydi.
2. **Transformer nega pozitsion kodlashga muhtoj?** Self-attention almashtirishga (permutation) nisbatan ekvivariant: tokenlar tartibini bilmaydi. Tartib kodlash orqali kiritiladi.
3. **Sababiy niqob nima uchun kerak va qanday amalga oshiriladi?** Avtoregressiv modelda i-pozitsiya kelajakni ko'rmasligi kerak; ballarda j>i ni −∞ qilib, softmax'dan keyin vazni 0 qilamiz.
4. **Attention'ning hisoblash murakkabligi?** Vaqt va xotira bo'yicha O(T²·d) / O(T²) — uzun kontekst qimmat; shu sabab Flash-attention, siyrak attention va h.k.
5. **Ko'p bosh bitta katta boshdan nimasi bilan yaxshi?** Turli pastki fazolarda turli munosabatlarni parallel o'rganadi; umumiy parametr soni bir xil.

## 8. Mashqlar

1. **(Oson)** `L` ni 6 ga, `n_layers` ni 1 ga o'zgartiring. Aniqlik qanday o'zgaradi? Nima uchun 1 qatlamda qiyinroq bo'lishi mumkin? Attention xaritasini chizing.
2. **(O'rta)** Vazifani "saralash" (sorting) ga o'zgartiring: y = sorted(x). Model hal qiladimi? Qadamlar sonini va aniqlikni solishtiring.
3. **(Qiyin)** Uzunlikka generalizatsiyani yaxshilang: o'qitishda L ni 4..8 oralig'ida tasodifiy tanlang (padding/SEP bilan), so'ng L=10 da sinab ko'ring. Sinusli va o'rganiladigan kodlash farq qiladimi? Natijani hisobot qiling.

## 9. Xulosa va qo'shimcha manbalar

Biz Transformer'ning barcha asosiy qismlarini — attention, niqob, pozitsion kodlash, blok — noldan yozdik va torch'ning rasmiy implementatsiyalari bilan solishtirdik (1e-10 – 1e-12). Kichik model teskari aylantirishni 99.7–100% aniqlikda o'rgandi, pozitsion kodlashsiz esa yecha olmadi; attention xaritasida aniq antidiagonal naqsh ko'rindi. Cheklov: o'rgatilgan uzunlikdan tashqariga chiqolmadi.

Manbalar:
- Vaswani va b., "Attention Is All You Need" (2017), arXiv:1706.03762
- Xiong va b., "On Layer Normalization in the Transformer Architecture" (2020), arXiv:2002.04745 (pre-LN)
- PyTorch hujjatlari: `torch.nn.functional.scaled_dot_product_attention`, `torch.nn.MultiheadAttention`
