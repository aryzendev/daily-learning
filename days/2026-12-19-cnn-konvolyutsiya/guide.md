<div class="cover" markdown="1">

# CNN: konvolyutsiya, pooling va backpropagation noldan

**Sana:** 2026-12-19 · **Daraja:** o'rta · **O'qish vaqti:** ~45 daqiqa

NumPy'da konvolyutsion neyron tarmoq (convolutional neural network, CNN) yozamiz va PyTorch bilan tekshiramiz.

</div>

## 1. Kirish
Qo'lyozma raqamni tanish, rentgen suratdan kasallikni topish, telefon kamerasida yuzni aniqlash — hammasi tasvir. Oddiy MLP rasmni uzun vektorga yozadi va piksellarning qo'shnilik munosabatini yo'qotadi; 224x224x3 rasm uchun birinchi qatlamning o'zi millionlab parametr talab qiladi. CNN esa qo'shnilikdan foydalanadi va juda kam parametr bilan ishlaydi.

Bugungi maqsad: `Conv2d`, `MaxPool2d` qatlamlarini forward **va backward** bilan noldan yozish, `sklearn.datasets.load_digits` (8x8 raqamlar) da o'qitish, MLP bilan solishtirish.

## 2. Intuitsiya
Tasavvur qiling, kichik "lupa" (masalan, 3x3 piksel) rasm bo'ylab yuradi va har joyda "bu yerda vertikal chiziq bormi?" deb so'raydi. Lupa bitta — uning ichidagi sonlar (yadro, kernel) butun rasm uchun bir xil. Shu sababli:

- **Parametrlarni ulashish (weight sharing):** bitta chiziq detektori rasmning istalgan joyida ishlaydi.
- **Lokal bog'lanish:** har bir chiqish faqat kichik oynaga bog'liq.
- **Pooling:** har 2x2 blokdan eng kuchli javobni olamiz — rasm kichrayadi, kichik siljishlarga sezgirlik kamayadi.

Qatlamlar ketma-ket: birinchisi oddiy chiziq/burchaklarni, keyingisi ulardan murakkabroq shakllarni topadi.

## 3. Matematika
Bitta kanal uchun konvolyutsiya (PyTorch'dagi kabi, aslida cross-correlation):

`y[i, j] = b + Σ_u Σ_v  K[u, v] · x[i + u, j + v]`

- `x` — kirish, `K` — yadro (k×k), `b` — siljish (bias), `y` — chiqish (feature map).
- Ko'p kanalda yig'indi kirish kanallari bo'yicha ham olinadi; har bir chiqish kanali (filtr) o'z yadro to'plamiga ega: `W` shakli (F, C, k, k).
- Chiqish o'lchami: `H_out = (H + 2·pad − k) / stride + 1`. Bizda k=3, pad=1, stride=1 → o'lcham saqlanadi.

**Kichik misol.** Kirish 4x4, yadro `[[1,0],[0,-1]]` (chap-yuqori − o'ng-pastki):

![](figures/konvolyutsiya_misol.png)

`y[0,0] = 1·1 + 1·(−1) = 0`, `y[0,1] = 2 − 3 = −1`, `y[1,2] = 3 − 0 = 3`.

**Backward.** Zanjir qoidasidan (`dout = ∂L/∂y`):

- `∂L/∂K[u,v] = Σ_{i,j} dout[i,j] · x[i+u, j+v]` — kirish "patch"lari bilan dout korrelyatsiyasi
- `∂L/∂b = Σ_{i,j} dout[i,j]`
- `∂L/∂x[i+u, j+v] += dout[i,j] · K[u,v]` — har bir chiqish o'z oynasiga gradientni "qaytarib sochadi"

**Max-pool backward:** chiqish = oynadagi maksimum, shuning uchun gradient faqat maksimal element joyiga boradi, qolganlarga 0.

**Parametrlar soni:** conv qatlam: `F·C·k·k + F`. Bizda: 8·1·9+8 = 80; 16·8·9+16 = 1168; Linear 64·10+10 = 650; jami **1898**. MLP (64-100-10): 7510.

## 4. Bosqichma-bosqich kod
**1) Forward — patch'larni ko'rinish (view) sifatida olamiz va einsum bilan ko'paytiramiz:**
```python
xp = np.pad(x, ((0,0),(0,0),(p,p),(p,p)))
patches = sliding_window_view(xp, (k, k), axis=(2, 3))   # (N, C, Ho, Wo, k, k)
out = np.einsum("nchwij,fcij->nfhw", patches, W) + b[None, :, None, None]
```
Sikl yo'q, nusxa ham ko'chirilmaydi — `sliding_window_view` xotirani bo'lishadi.

**2) Backward:**
```python
dW = np.einsum("nchwij,nfhw->fcij", patches, dout)
db = dout.sum(axis=(0, 2, 3))
for i in range(k):
    for j in range(k):
        dxp[:, :, i:i+Ho, j:j+Wo] += np.einsum("nfhw,fc->nchw", dout, W[:, :, i, j])
dx = dxp[:, :, p:p+H, p:p+W]       # padding'ni olib tashlaymiz
```

**3) Max-pool 2x2:** har bir blokni 4 elementli o'qqa keltiramiz, `argmax` ni eslab qolamiz:
```python
t = x.reshape(n,c,h//2,2,w//2,2).transpose(0,1,2,4,3,5).reshape(n,c,h//2,w//2,4)
arg = t.argmax(-1); out = t.max(-1)
# backward: np.put_along_axis(zeros, arg[..., None], d[..., None], axis=-1) va teskari reshape
```

**4) Yo'qotish:** softmax + kross-entropiya, log-softmax orqali barqaror:
```python
z = logits - logits.max(1, keepdims=True)
lse = np.log(np.exp(z).sum(1, keepdims=True))
loss = -(z - lse)[np.arange(n), y].mean();   dlogits = (softmax - onehot) / n
```

**5) Arxitektura:** `Conv(1→8)+ReLU+Pool → Conv(8→16)+ReLU+Pool → Flatten → Linear(64→10)`; Adam (lr=5e-3), batch 64, 25 epoxa. Kirish faqat train statistikasi bilan normallanadi.

**6) Tekshiruv:** og'irliklarni PyTorch'ga ko'chirib, forward va gradientlarni solishtiramiz (`tests/test_cnn.py`).

## 5. Natijalar va grafiklar
| Model | Parametrlar | Test aniqligi |
|---|---|---|
| CNN | 1 898 | 97.04% |
| MLP | 7 510 | 98.70% |

![](figures/oqitish_egri.png)

Ikkala model ham tez o'rganadi; MLP bu kichik ma'lumotda bir oz yuqoriroq. CNN 4 baravar kam parametr ishlatadi.

![](figures/filtrlar.png)

1-qatlam filtrlari: musbat (qizil) va manfiy (ko'k) qismlar yo'nalishli chekka/burchak detektorlariga o'xshaydi (8x8 va 3x3 hajmda talqin cheklangan).

![](figures/feature_maps.png)

Feature map'lar: har bir xarita kirishning boshqa jihatiga javob beradi.

![](figures/chalkashlik.png)

Chalkashlik matritsasi: xatolar asosan o'xshash raqamlar orasida.

![](figures/siljish.png)

Siljitilgan rasmlarda ikkala model keskin pasayadi (1 px: CNN 56%, MLP 46%; 2 px: 29% va 11%). CNN nisbatan chidamliroq, lekin **to'liq invariant emas** — pooling faqat qisman yordam beradi.

**Halol xulosa:** bu kichik ma'lumotda CNN MLP'dan yaxshi chiqmadi; bitta seed bilan farqlarni qat'iy deb bo'lmaydi.

## 6. Ko'p uchraydigan xatolar
- **Data leakage:** normallashtirish statistikasini (o'rta, std) test bilan birga hisoblash. Biz faqat train'dan oldik.
- **Shakl adashishi:** (N,C,H,W) va (N,H,W,C) ni aralashtirish; pool'dan keyin Linear kirish o'lchamini noto'g'ri hisoblash.
- **Konvolyutsiya va korrelyatsiya:** matematik konvolyutsiya yadroni ag'daradi; kutubxonalar odatda ag'darmaydi. O'rganiladigan yadro uchun farqi yo'q, lekin torch bilan solishtirganda muhim.
- **Backward'da `=` o'rniga `+=`:** bir piksel bir nechta oynaga tegishli, gradientlar yig'ilishi kerak.
- **Overfitting:** kichik ma'lumotda parametr ko'p bo'lsa; test aniqligini doim kuzating.
- **Gradient tekshirmaslik:** o'z qatlamingizni autograd yoki sonli gradient bilan tekshiring.

## 7. Intervyu savollari
1. **CNN nega MLP'dan rasm uchun yaxshi?** Lokal bog'lanish va parametrlarni ulashish: parametr kam, qo'shnilik saqlanadi, bir xil xususiyat istalgan joyda topiladi.
2. **Conv qatlam parametrlari soni?** `F·C·k·k + F`, rasm o'lchamiga bog'liq emas.
3. **Max-pool gradienti qanday o'tadi?** Faqat maksimal element joyiga; boshqalarga 0.
4. **Receptive field nima?** Chiqishdagi bitta piksel ta'sir ostida bo'lgan kirish sohasi; chuqurlashgan sari o'sadi.
5. **CNN siljishga invariantmi?** Konvolyutsiya *ekvivariant* (kirish siljisa, xarita ham siljiydi); invariantlik qisman pooling va Linear'dan keladi.

## 8. Mashqlar
1. **(Oson)** Kirish 28x28, k=5, pad=0, stride=1 uchun chiqish o'lchamini va F=6, C=1 bo'lganda parametrlar sonini hisoblang.
2. **(O'rta)** `MaxPool2d` o'rniga o'rtacha pooling (`AvgPool2d`) yozing, backward'ini torch bilan tekshiring.
3. **(Qiyin)** `stride` parametrini `Conv2d` ga qo'shing (forward va backward) va yangi test yozing. Keyin o'qitishda tasodifiy siljitish (augmentation) qo'shib, siljish grafigi qanday o'zgarishini o'lchang.

## 9. Xulosa va manbalar
CNN'ning yadrosi — kichik umumiy yadroning rasm bo'ylab siljishi. Backward uchta formuladan iborat (dK, db, dx) va max-pool'da gradient faqat g'olibga o'tadi. Qatlamlarimiz PyTorch bilan 1e-9 aniqlikda mos keldi.

Manbalar: [CS231n — Convolutional Networks](https://cs231n.github.io/convolutional-networks/); [PyTorch `nn.Conv2d` hujjati](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html); [Dumoulin & Visin, "A guide to convolution arithmetic"](https://arxiv.org/abs/1603.07285).
