<div class="cover" markdown="1">

# MLP va Backpropagation — noldan

**Sana:** 2026-12-10 · **Daraja:** boshlang'ich → o'rta · **O'qish vaqti:** ~40 daqiqa

NumPy'da ko'p qatlamli perseptron (MLP) va orqaga tarqatish (backpropagation), PyTorch autograd bilan tekshirilgan.

</div>

## 1. Kirish

Qo'lda yozilgan raqamlar rasmini (0–9) tanib olish kerak. Har rasm — 8×8 = 64 ta piksel. Chiziqli model bu yerda yetarli emas: raqamlar piksellarning murakkab, nochiziqli kombinatsiyasi bilan aniqlanadi. Neyron tarmoq (neural network) bunday bog'liqlikni qatlamma-qatlam o'rganadi. Pochta indeksini o'qish, chek summasini tanish — shunga o'xshash masalalar.

Tarmoqni o'qitish uchun har bir parametr (og'irlik) yo'qotishga qanchalik ta'sir qilishini bilish kerak — bu **gradient**. Uni samarali hisoblaydigan algoritm — **backpropagation**.

## 2. Intuitsiya

Tarmoq — ketma-ket qatlamlar: har qatlam oldingi natijani oladi, og'irliklarga ko'paytiradi, siljish qo'shadi va nochiziqli funksiyadan o'tkazadi. Oxirida tarmoq har sinf uchun ehtimollik beradi.

O'qitish: tarmoq xato qiladi → xatoni o'lchaymiz (yo'qotish, loss) → "qaysi og'irlikni qaysi tomonga surilsa xato kamayadi?" deb so'raymiz → kichik qadam suramiz. Backpropagation bu savolga javobni oxirgi qatlamdan boshlab **orqaga** qarab, har qatlamda oldingisining hisobini qayta ishlatib topadi. Xuddi zanjir bo'ylab "aybni taqsimlash" kabi.

## 3. Matematika

Qatlam *i* uchun (`a₀ = X`):

```
z_i = a_{i-1} · W_i + b_i          (chiziqli qism)
a_i = ReLU(z_i) = max(0, z_i)      (yashirin qatlamlar)
p   = softmax(z_L),  softmax(z)_k = exp(z_k) / Σ_j exp(z_j)
Loss = −(1/n) Σ log p[yi]          (kross-entropiya)
```

Belgilar: `W_i` — og'irliklar matritsasi (kirish × chiqish), `b_i` — siljish (bias), `n` — batch o'lchami, `y` — to'g'ri sinf.

**Asosiy natija:** softmax + kross-entropiya birgalikda juda sodda gradient beradi:

```
δ_L = ∂Loss/∂z_L = (p − onehot(y)) / n
```

Orqaga qarab:

```
∂Loss/∂W_i = a_{i-1}ᵀ · δ_i
∂Loss/∂b_i = Σ (δ_i qatorlar bo'yicha)
δ_{i-1}   = (δ_i · W_iᵀ) ⊙ [z_{i-1} > 0]     (⊙ — element bo'yicha ko'paytma, ReLU hosilasi)
```

**Kichik misol.** Bitta namuna, 3 sinf, `z = (2, 1, 0)`, to'g'ri sinf 0. `exp = (7.39, 2.72, 1)`, jami 11.11, `p = (0.665, 0.245, 0.090)`. Gradient: `p − onehot = (−0.335, 0.245, 0.090)`. Ya'ni 0-sinf logitini oshirish, qolganlarini kamaytirish kerak. Yo'qotish: `−ln 0.665 = 0.408`.

Yangilash (gradient tushish, gradient descent): `W ← W − lr · ∂Loss/∂W`, `lr` — o'rganish tezligi (learning rate).

## 4. Bosqichma-bosqich kod

**1-qadam. Ma'lumot.** Standartlashtirishni faqat train to'plamidan hisoblaymiz:

```python
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
```

**2-qadam. Softmax** (barqaror — maksimumni ayiramiz, aks holda `exp` to'lib ketadi):

```python
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
```

**3-qadam. Initsializatsiya.** ReLU uchun He: `std = sqrt(2 / kirish_soni)`.

```python
self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
self.b = [np.zeros(b) for b in sizes[1:]]
```

**4-qadam. To'g'ri o'tish.** Oraliq `a_i` larni backward uchun saqlaymiz:

```python
a = X; cache = [X]
for i, (W, b) in enumerate(zip(self.W, self.b)):
    z = a @ W + b
    last = i == len(self.W) - 1
    a = z if last else np.maximum(0, z)
    cache.append(a)
return softmax(z)
```

**5-qadam. Orqaga o'tish:**

```python
delta = softmax(cache[-1]); delta[np.arange(n), y] -= 1; delta /= n
for i in reversed(range(L)):
    gW[i] = cache[i].T @ delta
    gb[i] = delta.sum(axis=0)
    if i > 0:
        delta = (delta @ self.W[i].T) * (cache[i] > 0)
```

**6-qadam. SGD va mini-batch.** Har epoxada ma'lumotni aralashtiramiz, 64 talik bo'laklar bilan `forward → backward → W -= lr*gW`.

**7-qadam. Tekshiruv.** NumPy gradientini PyTorch autograd bilan solishtiramiz (og'irliklarni nusxalab, `W` ni transponirlab).

## 5. Natijalar va grafiklar

| Model | Test aniqligi |
|---|---|
| NumPy (noldan) | 0.9667 |
| PyTorch | 0.9711 |
| sklearn MLPClassifier | 0.9689 |

Gradientlarning NumPy va autograd o'rtasidagi maksimal farqi ≈ 1e-17 — ya'ni formulalar to'g'ri.

![O'qitish egri chiziqlari](figures/oqitish_egri.png)

Yo'qotish ikkala implementatsiyada deyarli bir xil tushadi, test aniqligi ~97% ga chiqadi. Farqlar (~0.4%) ≈ 5 ta namuna — tasodifiy initsializatsiya/batch tartibidan.

![Chalkashlik matritsasi](figures/chalkashlik.png)

Diagonal ustun, xatolar kam va tarqoq. Chalkashlik matritsasi (confusion matrix) qaysi raqamlar aralashishini ko'rsatadi.

![O'rganish tezligi](figures/lr_taqqoslash.png)

30 epoxadan keyin yakuniy yo'qotish: `lr=0.001` → 1.79 (juda sekin), `0.01` → 0.363, `0.1` → 0.037, `0.5` → 0.0044. Bu kichik, oson masalada katta lr ishladi; chuqurroq tarmoqlarda esa katta lr ko'pincha uzoqlashishga (divergence) olib keladi.

## 6. Ko'p uchraydigan xatolar

- **Ma'lumot sizib chiqishi (data leakage):** standartlashtirishni butun to'plamda hisoblash. Faqat train'da hisoblang.
- **Shakl xatolari:** `W` ni `(chiqish, kirish)` yoki `(kirish, chiqish)` deb adashtirish; PyTorch `nn.Linear` og'irligi `(chiqish, kirish)`.
- **Barqaror bo'lmagan softmax / log(0):** maksimumni ayiring, `log` ichiga kichik `eps` qo'shing.
- **Gradientni `n` ga bo'lishni unutish** — lr samarali n marta katta bo'lib qoladi.
- **Noto'g'ri initsializatsiya:** hammasi nol bo'lsa neyronlar simmetrik qoladi va bir xil o'rganadi.
- **Backward'ni tekshirmaslik** — sonli farq bilan gradient tekshiruvini qiling.

## 7. Intervyu savollari

1. **Backpropagation nima?** Zanjir qoidasi asosida yo'qotishning barcha parametrlar bo'yicha gradientini bitta orqaga o'tishda, oraliq natijalarni qayta ishlatib hisoblash algoritmi.
2. **Nega aktivatsiya funksiyasi kerak?** Nochiziqlik bo'lmasa ko'p qatlam bitta chiziqli qatlamga aylanadi.
3. **Nega softmax + cross-entropy gradienti `p − y`?** Softmax Yakobiani va log hosilasi qisqarib, sodda ifoda qoladi; ham barqaror hisoblash imkonini beradi.
4. **Nega He initsializatsiya?** ReLU nollarning yarmini o'chiradi, dispersiyani saqlash uchun `2/n_in` kerak; aks holda signal qatlamlarda so'nadi yoki portlaydi.
5. **Gradient tekshiruvi (gradient checking) qanday ishlaydi?** `(L(w+ε) − L(w−ε)) / 2ε` bilan analitik gradient solishtiriladi.

## 8. Mashqlar

1. **(Oson)** Yashirin qatlam o'lchamini 8, 16, 64, 128 qilib sinab, test aniqligi grafigini chizing.
2. **(O'rta)** ReLU o'rniga `tanh` ni qo'shing (hosilasi: `1 − tanh²`) va natijalarni solishtiring. Gradient tekshiruvidan o'tkazing.
3. **(Qiyin)** L2 regulyarizatsiya (weight decay) va momentum'ni `step` ga qo'shing; test aniqligi va train/test yo'qotish farqiga ta'sirini o'lchang.

## 9. Xulosa va qo'shimcha manbalar

Backpropagation — zanjir qoidasining tartibli qo'llanilishi: oldinga o'tishda qiymatlarni saqlaymiz, orqaga o'tishda `δ` ni qatlamma-qatlam uzatamiz. Biz buni NumPy'da yozdik va autograd bilan 1e-17 aniqlikda mosligini ko'rdik.

Manbalar:
- Goodfellow, Bengio, Courville — *Deep Learning*, 6-bob (deeplearningbook.org)
- Stanford CS231n — Backpropagation konspekti (cs231n.github.io/optimization-2)
- PyTorch Autograd qo'llanmasi (pytorch.org/tutorials)
