<div class="cover" markdown="1">

# Attention mexanizmi: noldan

**Scaled dot-product va multi-head self-attention — NumPy'da qo'lda, PyTorch bilan tekshirilgan**

Sana: 2026-12-22 · Daraja: o'rta · O'qish vaqti: ~45 daqiqa

</div>

## 1. Kirish

Gapni tarjima qilayotganda "u" so'zining kimga tegishli ekanini bilish uchun gapning boshqa so'zlariga qaraymiz. Oddiy tarmoq (MLP) kirishni qat'iy joylashuv bilan ko'radi, RNN esa so'zlarni birma-bir o'qib, uzoq so'zlarni "unutadi". **Diqqat (attention)** mexanizmi har bir elementga *istalgan* boshqa elementga to'g'ridan-to'g'ri qarash imkonini beradi va qarash kuchini o'zi o'rganadi.

Bugun biz: (1) attention'ni forward va backward bilan NumPy'da yozamiz; (2) PyTorch bilan tekshiramiz; (3) "kalit-qiymat eslab qolish" vazifasida uni tartibsiz baseline bilan solishtiramiz.

![Formulalar](figures/formula.png)

## 2. Intuitsiya

Kutubxonada qidiruv: sizda **so'rov (query)** bor ("ML kitoblari"). Har bir kitobning **kaliti (key)** — mavzusi, **qiymati (value)** — mazmuni. So'rovni har bir kalit bilan solishtirasiz (o'xshashlik), o'xshashlarni ko'proq e'tiborga olib, qiymatlarning *vaznli o'rtachasini* olasiz. Self-attention'da so'rov, kalit va qiymatlar bir xil ketma-ketlikdan o'zgartirib olinadi: har token boshqa tokenlarga "savol beradi".

## 3. Matematika

Kirish $X \in \mathbb{R}^{T\times D}$ (T token, D o'lcham). Proyeksiyalar:

- `Q = X·Wq`, `K = X·Wk`, `V = X·Wv` (har biri T×dk)
- Ballar: `S = Q·Kᵀ / √dk` (T×T; `S[i,j]` — i-token j-tokenga qanchalik qiziqadi)
- Vaznlar: `A = softmax(S)` (qator bo'yicha; har qator yig'indisi 1)
- Chiqish: `O = A·V`

**Nega √dk?** Agar q va k koordinatalari mustaqil, o'rtachasi 0, dispersiyasi 1 bo'lsa, `q·k` ning dispersiyasi `dk` ga teng. Ballar katta bo'lsa softmax deyarli one-hot bo'lib qoladi va gradienti ~0 (grafikda $d_k=256$ da max(A)=0.937, bo'lgandan keyin 0.359).

![Nega sqrt(dk)](figures/nega_sqrt_dk.png)

**Backward (zanjir qoidasi).** `dO` berilgan bo'lsin:

- `dV = Aᵀ·dO`
- `dA = dO·Vᵀ`
- `dS = A ⊙ (dA − Σⱼ dA⊙A) / √dk` (softmax Yakobiani qator bo'yicha)
- `dQ = dS·K`, `dK = dSᵀ·Q`

Kichik misol: bitta qatorda `A=[0.5,0.5]`, `dA=[1,0]` bo'lsa, `Σ dA⊙A = 0.5`, `dS ∝ [0.5·0.5, 0.5·(−0.5)] = [0.25, −0.25]` — yig'indi 0: softmax kirishlariga bir xil qo'shimcha ta'sir qilmaydi.

**Multi-head.** D ni H ta boshga bo'lamiz (dh = D/H), har bosh o'z Wq, Wk, Wv bilan attention hisoblaydi, natijalar yopishtirilib `Wo` ga ko'paytiriladi.

**Maska.** Causal maskada `j>i` joylarga ball sifatida $-\infty$ (kodda −1e30) qo'yiladi → softmax'dan keyin 0.

![Maska](figures/maska.png)

## 4. Bosqichma-bosqich kod

**Qadam 1 — barqaror softmax.** Maksimumni ayirish natijani o'zgartirmaydi, lekin overflow'dan saqlaydi:

```python
def softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)
```

**Qadam 2 — SDPA forward.**

```python
def sdpa_forward(Q, K, V, mask=None):
    dk = Q.shape[-1]
    S = Q @ np.swapaxes(K, -1, -2) / np.sqrt(dk)
    if mask is not None:
        S = np.where(mask, -1e30, S)
    A = softmax(S, axis=-1)
    return A @ V, A, (Q, K, V, A)
```

**Qadam 3 — SDPA backward.** Yuqoridagi formulalarning to'g'ridan-to'g'ri yozuvi:

```python
def sdpa_backward(dO, cache):
    Q, K, V, A = cache
    dV = np.swapaxes(A, -1, -2) @ dO
    dA = dO @ np.swapaxes(V, -1, -2)
    dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True)) / np.sqrt(Q.shape[-1])
    return dS @ K, np.swapaxes(dS, -1, -2) @ Q, dV
```

**Qadam 4 — multi-head.** `reshape(B,T,H,dh).transpose(0,2,1,3)` bilan boshlarga bo'lamiz, SDPA'ni barcha boshlarga bir yo'la qo'llaymiz, `transpose` + `reshape` bilan qayta yopishtiramiz va `Wo` ga ko'paytiramiz. Backward'da `dWq = Xᵀ·dQ` (batch bo'yicha yig'ib) va `dX = dQ·Wqᵀ + dK·Wkᵀ + dV·Wvᵀ`.

**Qadam 5 — vazifa.** Har misolda 6 ta (kalit, qiymat) tokeni va oxirida so'rov kaliti (qiymat o'rniga NULL). Token embeddingi = `Ek[kalit] + Ev[qiymat]`. Model: embedding → self-attention + residual → oxirgi pozitsiya → chiziqli qatlam (8 sinf). Baseline: juftliklar embeddingining *o'rtachasi* + so'rov embeddingi → MLP.

**Qadam 6 — tekshirish.** NumPy chiqishi va gradientlari `torch.softmax`, `F.scaled_dot_product_attention` va autograd bilan solishtiriladi (testlarda).

## 5. Natijalar va grafiklar

![O'qitish egri chiziqlari](figures/oqitish_egri.png)

Attention modeli yo'qotishni ~0 gacha tushirdi va test aniqligi **100%**; baseline 35.3% (tasodifiy 12.5%) da to'xtadi. Sababi: o'rtachalash juftlikni (qaysi qiymat qaysi kalitniki) yo'q qiladi, attention esa so'rov bilan mos kalitni topadi.

![Diqqat xaritalari](figures/diqqat_xaritasi.png)

Qizil chiziq — to'g'ri kalit pozitsiyasi. So'rov tokeni diqqatining deyarli hammasini aynan shu tokenga beradi (4000 test misolida argmax 100% to'g'ri). Model qoidani o'zi kashf etdi — buni biz unga aytmadik.

| Tekshiruv | Natija |
|---|---|
| NumPy ↔ torch SDPA | < 1e-10 |
| NumPy ↔ autograd gradientlari | < 1e-9 |
| Attention test aniqligi | 100% |
| Bag baseline | 35.3% |

Halol eslatma: vazifa sintetik va oson; 100% real ma'lumotdagi sifatni anglatmaydi.

## 6. Ko'p uchraydigan xatolar

- **$\sqrt{d_k}$ ni unutish** — softmax to'yinadi, o'qitish sekinlashadi yoki beqaror bo'ladi.
- **Softmax'ni noto'g'ri o'q bo'yicha olish** — qator (kalitlar bo'yicha) bo'lishi kerak, ustun emas.
- **Maskada 0 qo'yish** — $-\infty$ (yoki juda katta manfiy) qo'yish kerak; 0 qo'yilsa softmax baribir ularga vazn beradi.
- **Pozitsiya kodlashni unutish** — self-attention tartibni ko'rmaydi (testda isbotlangan: permutatsiya-ekvivariant).
- **Shakl xatolari** — `reshape` ni `transpose`siz qilish boshlarni aralashtirib yuboradi; faqat shakl mos kelgani to'g'rilikni bildirmaydi, autograd bilan tekshiring.
- **Padding'ni maskalamaslik** — bo'sh tokenlar ham diqqat oladi.

## 7. Intervyu savollari

1. **Nega $QK^\top$ ni $\sqrt{d_k}$ ga bo'lamiz?** Skalyar ko'paytma dispersiyasi $d_k$ ga o'sadi; bo'lmasa softmax to'yinib, gradient yo'qoladi.
2. **Self-attention'ning murakkabligi?** Vaqt va xotira $O(T^2 \cdot d)$ — ketma-ketlik uzunligiga kvadratik.
3. **Nega multi-head?** Har bosh turli munosabatni (sintaksis, yaqinlik, ...) alohida pastroq o'lchamli fazoda o'rganadi; umumiy hisob taxminan bir xil.
4. **Self-attention tartibni bilarmi?** Yo'q, permutatsiya-ekvivariant; pozitsiya embedding yoki rotary/sinusoidal kodlash kerak.
5. **Causal maska nima uchun?** Til modelida i-token kelajakdagi tokenlarni ko'rmasligi uchun (aks holda javobni "ko'rib" oladi).

## 8. Mashqlar

1. **(Oson)** `sdpa_forward` ga $d_k=1$ va `Q=K=V=[[1],[2],[3]]` bering; `A` ni qo'lda hisoblab kod bilan solishtiring.
2. **(O'rta)** Eslab qolish vazifasida `P` ni 6 dan 16 gacha oshiring (kalitlar sonini ham). Aniqlik qanday o'zgaradi? Diqqat xaritasi-chi?
3. **(Qiyin)** Sinusoidal pozitsiya kodlash qo'shing va tokenlar *tartibiga* bog'liq vazifa yarating (masalan, "so'rov — oldingi tokenning qiymati"); NumPy MHA'ga layer-norm va MLP qo'shib to'liq Transformer blokining backward'ini yozing va autograd bilan tekshiring.

## 9. Xulosa va qo'shimcha manbalar

Attention — so'rovni kalitlar bilan solishtirib, qiymatlarning vaznli o'rtachasini olish. Bugun uning backward'ini ham qo'lda chiqardik (softmax Yakobiani — asosiy qiyinchilik), $\sqrt{d_k}$ ning ahamiyatini ko'rdik va attention tartibsiz baseline qila olmagan vazifani 100% hal qilganini kuzatdik.

Manbalar:

- Vaswani va b., "Attention Is All You Need" (2017): https://arxiv.org/abs/1706.03762
- Jay Alammar, "The Illustrated Transformer": https://jalammar.github.io/illustrated-transformer/
- PyTorch hujjati: `torch.nn.functional.scaled_dot_product_attention`
