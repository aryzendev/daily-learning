<div class="cover" markdown="1">

# LSTM va RNN: vaqt bo'yicha backpropagation noldan

**Sana:** 2026-12-25 · **Daraja:** o'rta · **O'qish vaqti:** ~45 daqiqa

Deep Learning, ketma-ketlik modellari · NumPy · PyTorch bilan tekshirilgan

</div>

## 1. Kirish

Ketma-ketlik ma'lumotida (gap, vaqt qatori, sensor oqimi) hozirgi javob ko'pincha **uzoq oldingi** kuzatuvga bog'liq. Misol: "Men Fransiyada o'sganman... [uzun matn] ... shuning uchun men ... tilida gapiraman" — javob uchun boshidagi so'z kerak. Oddiy MLP kirishni bir martalik oladi va tartibni bilmaydi. **Rekurrent neyron tarmoq (RNN)** esa ketma-ketlikni qadamma-qadam o'qiydi va "xotira" vektorini (yashirin holat, hidden state) yangilab boradi.

Muammo: oddiy RNN uzoq xotirani o'rganolmaydi, chunki gradient yo'lda yo'qoladi. **LSTM** (Long Short-Term Memory) shuning uchun ixtiro qilingan. Bugun ikkalasini ham NumPy'da noldan yozamiz, PyTorch bilan tekshiramiz va farqini tajribada ko'ramiz.

## 2. Intuitsiya

- **RNN**: har qadamda eski xotirani butunlay qayta yozadi: `yangi xotira = tanh(kirish va eski xotira aralashmasi)`. Xuddi har soatda yozuvingizni o'chirib, qaytadan "xulosa" yozgandek — eski ma'lumot tezda xiralashadi.
- **LSTM**: alohida "konveyer lenta" (hujayra holati c) bor. Uch "eshik" boshqaradi: **unutish** (lentadagi eskisining qancha qismi qolsin), **kirish** (yangidan nima qo'shilsin), **chiqish** (lentadan nima ko'rinsin). Eshik "qoldir" desa, ma'lumot lentada deyarli o'zgarmay ko'p qadam yuradi va gradient ham shu yo'ldan so'nmay qaytadi.

## 3. Matematika

Belgilar: x_t — t-qadamdagi kirish, h_t — yashirin holat, c_t — hujayra holati, σ — sigmoid (0..1), ⊙ — elementma-element ko'paytma, W — og'irliklar, b — siljish (bias).

**RNN:** `h_t = tanh(x_t·Wx + h_(t-1)·Wh + b)`

**LSTM:**

![LSTM formulalari](figures/formula.png)

**Nima uchun RNN gradienti yo'qoladi?** Zanjir qoidasi bo'yicha
`∂h_T/∂h_t = ∏ (Wh^T · diag(1 − h_k²))` — T−t ta matritsa ko'paytmasi. Agar har biri 1 dan kichik bo'lsa, natija eksponensial kichrayadi (0.5^40 ≈ 1e-12). Katta bo'lsa — portlaydi (exploding).

**LSTM'da:** `∂c_t/∂c_(t-1) = f_t` (diagonal). Agar f_t ≈ 1 bo'lsa, gradient deyarli o'zgarmay o'tadi. Kichik hisob: f=0.73 (bias=1 da σ(1)) bo'lsa 0.73^25 ≈ 4e-4, f=0.95 (σ(3)) bo'lsa 0.95^25 ≈ 0.28. Shuning uchun **unutish bias'ini katta (1–3) qilib boshlash** muhim.

**BPTT backward (LSTM, bir qadam):** dh = (yo'qotishdan kelgan) + (keyingi qadamdan kelgan);
`do = dh·tanh(c)`, `dc = dh·o·(1−tanh²(c)) + dc_keyingi`, `di = dc·g`, `df = dc·c_(t-1)`, `dg = dc·i`, `dc_oldingi = dc·f`. Keyin har bir darvoza uchun sigmoid/tanh hosilasi (σ' = σ(1−σ), tanh' = 1−tanh²) qo'llanadi va to'rttasi `dz` ga yig'iladi: `dWx += x^T dz`, `dWh += h_(t-1)^T dz`, `db += Σdz`, `dh_oldingi = dz·Wh^T`.

## 4. Bosqichma-bosqich kod

**1-qadam. Barqaror sigmoid** (katta manfiy x da exp overflow bermasligi uchun):

```python
def sigmoid(x):
    return np.where(x >= 0, 1/(1+np.exp(-np.abs(x))),
                    np.exp(-np.abs(x))/(1+np.exp(-np.abs(x))))
```

**2-qadam. Parametrlar.** To'rt darvoza og'irligi bitta katta matritsada (D×4H) — tezroq va PyTorch tartibi (i, f, g, o) bilan bir xil:

```python
self.Wx = rng.uniform(-k, k, (D, 4*H)); self.Wh = rng.uniform(-k, k, (H, 4*H))
self.b = np.zeros(4*H); self.b[H:2*H] = forget_bias
```

**3-qadam. Forward** (har qadamda hamma kerakli oraliq qiymatlarni keshlaymiz):

```python
z = X[:, t] @ self.Wx + h @ self.Wh + self.b
i, f = sigmoid(z[:, :H]), sigmoid(z[:, H:2*H])
g, o = np.tanh(z[:, 2*H:3*H]), sigmoid(z[:, 3*H:])
c_new = f*c + i*g;  h_new = o*np.tanh(c_new)
```

**4-qadam. Backward.** Vaqt bo'yicha teskari yuramiz va `dh_next`, `dc_next` ni olib yuramiz (yuqoridagi formulalar):

```python
dh = dHs[:, t] + dh_next
do = dh*tc;  dc = dh*o*(1-tc**2) + dc_next
di, df, dg = dc*g, dc*c_prev, dc*i;  dc_next = dc*f
dz = np.concatenate([di*i*(1-i), df*f*(1-f), dg*(1-g**2), do*o*(1-o)], axis=1)
grads["Wx"] += x.T @ dz;  grads["Wh"] += h_prev.T @ dz;  grads["b"] += dz.sum(0)
dh_next = dz @ self.Wh.T
```

**5-qadam. Tasniflagich.** Oxirgi h_T → chiziqli qatlam → softmax + kross-entropiya. Yo'qotish faqat oxirgi qadamga bog'liq, shuning uchun `dHs` faqat oxirgi qatorda nolmas.

**6-qadam. Vazifa.** Uzunligi T bo'lgan tasodifiy tokenlar (4 ta sinf); javob — **birinchi** token. Qolgan T−1 token — shovqin. O'qitish: Adam + gradient kesish (norma ≤ 5).

**7-qadam. Tekshiruv.** PyTorch `nn.LSTM` ga bir xil og'irliklarni nusxalab, forward va `backward()` natijalarini solishtiramiz (farq < 1e-9).

## 5. Natijalar va grafiklar

**Gradient oqimi (o'qitilmagan, T=40):**

![gradient oqimi](figures/gradient_oqimi.png)

Oxirgi qadamdagi gradient normasi 1 deb olinsa, boshiga (t=0) yetib borgani: RNN 7.4e-10 (amalda nol), LSTM bias=1 da 2.1e-4, bias=3 da 0.32.

**O'qitish egri chiziqlari:**

![o'qitish](figures/oqitish_egri.png)

Kulrang chiziq — tasodifiy taxmin (ln 4 ≈ 1.386). Ko'rinadiki, T o'sganda RNN uzoq "plato"da turadi; ba'zi seed'larda u 200–750 qadamdan keyin chiqib ketadi, ba'zilarida chiqmaydi. LSTM barcha 6 ta urinishda o'rgandi.

![aniqlik vs T](figures/aniqlik_vs_T.png)

| T | RNN (2 seed) | LSTM (2 seed) |
|---|---|---|
| 10 | 1.00, 1.00 | 1.00, 1.00 |
| 25 | 0.235, 1.00 | 1.00, 1.00 |
| 40 | 0.995, 0.25 | 1.00, 1.00 |

**Unutish bias'i ablyatsiyasi (T=25):**

![forget bias](figures/forget_bias.png)

Bias 0 va 1 da LSTM o'rganmadi (0.26, 0.25), bias 3 da — 1.00. **Halol eslatma:** seed'lar kam (2), shuning uchun bu aniq statistik isbot emas, balki ishonchli ko'rsatkich. Va "LSTM har doim RNN'dan yaxshi" degan xulosa chiqmaydi: RNN ham ba'zan o'rganadi.

## 6. Ko'p uchraydigan xatolar

- **Unutish bias'ini 0 qoldirish** — uzoq xotira o'rganilmaydi (yuqoridagi ablyatsiya).
- **Gradient kesmaslik** — RNN'da gradient portlashi NaN beradi.
- **Darvoza tartibini aralashtirish** (i,f,g,o) — kutubxona bilan solishtirganda og'irliklar mos kelmaydi.
- **Backward'da `dh_next` va `dc_next` ni qaytadan nollash** yoki `c_prev` ni keshlamaslik.
- **Gradient tekshiruvisiz ishonish** — backward'ni har doim autograd yoki sonli gradient bilan tekshiring.
- Yagona seed bo'yicha xulosa chiqarish — natija initsializatsiyaga juda bog'liq.

## 7. Intervyu savollari

1. **RNN'da gradient nega yo'qoladi?** Zanjir qoidasi T ta Jakobian ko'paytmasini beradi; ularning xos qiymatlari/tanh hosilasi 1 dan kichik bo'lsa eksponensial so'nadi.
2. **LSTM buni qanday yumshatadi?** Hujayra holati additiv yangilanadi: ∂c_t/∂c_(t−1)=f_t, unutish darvozasi 1 ga yaqin bo'lsa gradient so'nmaydi.
3. **Nega unutish bias'i 1 dan boshlanadi?** Boshida xotirani saqlash (f≈1) yaxshi boshlang'ich; aks holda f≈0.5 ham 0.5^T ga olib keladi.
4. **Gradient kesish nima va nima uchun?** Normasi chegaradan oshsa gradientni kichraytirish; portlashni oldini oladi, yo'nalishni saqlaydi.
5. **Transformer LSTM'dan nimasi bilan farq qiladi?** Attention har qadamdan har qadamga to'g'ridan-to'g'ri yo'l beradi (parallel hisob, uzun masofa), lekin O(T²) xotira kerak.

## 8. Mashqlar

1. **(Oson)** `run.py` da T=40 uchun LSTM'ni forget bias = 0, 1, 2, 3, 5 bilan o'qitib, aniqlikni jadvalga yozing.
2. **(O'rta)** GRU ni noldan yozing (qayta o'rnatish va yangilash darvozalari), `nn.GRU` bilan 1e-9 aniqlikda solishtiring.
3. **(Qiyin)** Vazifani murakkablashtiring: javob = ketma-ketlikdagi ikkita marker token qiymatlarining yig'indisi (mod 4), markerlar tasodifiy joylarda. LSTM ni o'qiting, T=50 gacha yetkazing va kesish (clipping) ta'sirini o'lchang.

## 9. Xulosa va qo'shimcha manbalar

RNN — oddiy, lekin uzoq xotirada gradient yo'qoladi. LSTM additiv hujayra holati va darvozalar orqali gradient yo'lini ochiq qoldiradi; unutish bias'i initsializatsiyasi esa amalda hal qiluvchi. Biz forward va BPTT'ni noldan yozdik va PyTorch bilan 1e-9 aniqlikda tasdiqladik.

Manbalar: Hochreiter & Schmidhuber, "Long Short-Term Memory" (1997); Pascanu va boshq., "On the difficulty of training RNNs" (2013); C. Olah, "Understanding LSTM Networks" (blog).
