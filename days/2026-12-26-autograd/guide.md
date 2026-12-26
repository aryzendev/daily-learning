<div class="cover" markdown="1">

# Avtomatik differensiallash (autograd) noldan

**ML uchun matematik asos**

Sana: 2026-12-26 · Daraja: o'rta · O'qish vaqti: ≈ 50 daqiqa

</div>

## 1. Kirish

Neyron tarmoqni o'qitish — yo'qotish funksiyasining (loss function) parametrlar bo'yicha gradientini topib, parametrlarni shu tomonga surish. Tarmoq katta va murakkab bo'lsa, gradientni qo'lda chiqarish mumkin emas. PyTorch'da `loss.backward()` deb yozasiz va hamma gradient tayyor bo'ladi. Bu sehr emas: bu **teskari rejimli avtomatik differensiallash (reverse-mode automatic differentiation)**. Bugun uni NumPy'da noldan yozamiz.

Real misol: siz yangi aktivatsiya funksiyasi o'ylab topdingiz. Faqat uning oldinga hisoblanishini (forward) yozasiz — hosilasini qo'lda chiqarish shart emas.

## 2. Intuitsiya

Hisoblashni qadamlarga bo'lamiz: har qadam oddiy amal (qo'shish, ko'paytirish, `tanh`...). Natijada amallardan iborat **hisoblash grafigi (computational graph)** paydo bo'ladi. Har bir oddiy amalning o'z hosilasini biz bilamiz (lokal hosila). Butun hosilani esa zanjir qoidasi (chain rule) beradi: oxirgi natijadan boshlab orqaga yurib, "bu tugun yakuniy natijaga qanchalik ta'sir qiladi" degan sonni (gradient) tugundan tugunga uzatamiz.

Nega teskari yo'nalish? Tarmoqda parametrlar millionlab, yo'qotish esa bitta son. Teskari rejim **bitta** o'tishda hamma parametr gradientini beradi. Oldinga rejim esa har bir parametr uchun alohida o'tish talab qilardi.

## 3. Matematika

```
y = f(g(x))      =>   dy/dx = f'(g(x)) · g'(x)             (zanjir qoidasi)
Tugun v uchun:   v̄ = ∂L/∂v   ("adjoint" — yakuniy L ning v ga sezgirligi)
Qoida:           ū += v̄ · ∂v/∂u     (u — v ning kirishi)
```

Belgilar: L — skalyar yo'qotish, v̄ — L ning v bo'yicha hosilasi, `+=` — yig'ish: agar u bir necha joyda ishlatilsa, hosilalar **qo'shiladi**.

Amallarning lokal qoidalari (v — natija, kirishlar a, b):

| Amal | Orqaga qoida |
|------|--------------|
| v = a + b | ā += v̄, b̄ += v̄ |
| v = a · b | ā += v̄·b, b̄ += v̄·a |
| v = exp(a) | ā += v̄·v |
| v = tanh(a) | ā += v̄·(1 − v²) |
| v = log(a) | ā += v̄ / a |
| C = A B (matritsa) | Ā += C̄ Bᵀ, B̄ += Aᵀ C̄ |
| v = logsumexp(a) | ā += v̄ · softmax(a) |

**Kichik hisob.** f = (x·y + y)², x=2, y=3. Oldinga: p = x·y = 6, q = p + y = 9, f = q² = 81. Orqaga: f̄ = 1; q̄ = 2q = 18; p̄ = 18, ȳ(q dan) = 18; x̄ = p̄·y = 54; ȳ(p dan) = p̄·x = 36 → ȳ = 18 + 36 = 54. Tekshiruv: ∂f/∂y = 2(xy+y)(x+1) = 2·9·3 = 54 ✓.

**Matmul qoidasi nima uchun shunday?** C = A B, C_ij = Σ_k A_ik B_kj. ∂L/∂A_ik = Σ_j C̄_ij B_kj = (C̄ Bᵀ)_ik. Shakllar ham mos keladi — shakllar tekshiruvi eng yaxshi "aql" testi.

## 4. Bosqichma-bosqich kod

**1-qadam. Tensor sinfi:** ma'lumot, gradient va "kimdan kelgan" (`_prev`) ni saqlaydi.

```python
class Tensor:
    def __init__(self, data, requires_grad=False, _prev=(), _op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self._prev = _prev
        self._backward = lambda: None
```

**2-qadam. Amal = natija + orqaga funksiya.** Ko'paytirish misolida:

```python
def __mul__(self, o):
    out = Tensor(self.data * o.data, requires_grad=True, _prev=(self, o))
    def _b():
        self._accum(out.grad * o.data)
        o._accum(out.grad * self.data)
    out._backward = _b
    return out
```

**3-qadam. Gradientni yig'ish va broadcasting.** Agar `b` shakli (1, n) bo'lib, (m, n) ga kengaygan bo'lsa, gradient m bo'yicha yig'ilishi kerak:

```python
def _unbroadcast(grad, shape):
    while grad.ndim > len(shape): grad = grad.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1: grad = grad.sum(axis=i, keepdims=True)
    return grad
```

**4-qadam. `backward()`:** topologik tartib (har tugun o'z kirishlaridan keyin) qurib, teskari yuriladi.

```python
def backward(self):
    topo, seen = [], set()
    def build(v):
        if id(v) in seen: return
        seen.add(id(v))
        for p in v._prev: build(p)
        topo.append(v)
    build(self)
    self.grad = np.ones_like(self.data)
    for v in reversed(topo): v._backward()
```

**5-qadam. Barqaror kross-entropiya:** `mean(logsumexp(z) − z_y)`; logsumexp maksimumni ayirib hisoblanadi, shuning uchun z=1000 bo'lsa ham overflow bo'lmaydi.

**6-qadam. MLP va SGD:** `h = tanh(h @ W + b)` qatlamlari, `p.data -= lr * p.grad`.

## 5. Natijalar va grafiklar

![Har bir amal gradienti torch bilan](figures/amal_xatolari.png)

13 ta amalning hammasida bizning gradient torch bilan ~1e-16 (mashina aniqligi) darajasida mos. Nol xato logarifmik o'qda 1e-18 deb chizilgan.

![Sonli gradient xatosi](figures/sonli_gradient_eps.png)

Sonli gradient (f(x+ε) − f(x−ε))/2ε da ε katta bo'lsa **kesish xatosi** (Teylor qoldig'i ~ε²), ε juda kichik bo'lsa **yaxlitlash xatosi** (~1e-16/ε) ustun. Eng yaxshi nuqta ε≈1e-6, xato ≈5e-11. Autograd bu muammoga ega emas — u aniq (analitik) hosila beradi. Sonli gradient esa faqat **tekshiruv** vositasi.

![O'qitish egri chizig'i](figures/oqitish_egri.png)

Bir xil boshlang'ich og'irlik va bir xil qadam bilan bizning autograd va torch loss egri chiziqlari amalda ustma-ust (farq ≈ 2e-16). Loss 0.751 dan 0.081 gacha tushdi.

![Qaror chegarasi](figures/qaror_chegarasi.png)

make_moons ma'lumotida tanh-MLP egri chegara o'rgandi: train aniqligi 0.981, test aniqligi 0.950 (shovqin noise=0.2 tufayli 100% bo'lishi mumkin emas).

## 6. Ko'p uchraydigan xatolar

1. **Gradientni almashtirish o'rniga yig'masligi** (`grad = g` o'rniga `grad += g`): tugun ikki marta ishlatilsa (`x*x`) gradient yarmi yo'qoladi. Test: `(x*x + x)` uchun 2x+1.
2. **Broadcasting gradientini yig'ishni unutish:** `b` ning gradient shakli (m, n) bo'lib qoladi, shakl mos kelmaydi.
3. **Qadamlar orasida `zero_grad` qilmaslik:** gradientlar epoxalar bo'yicha to'planib ketadi.
4. **Barqaror bo'lmagan softmax/log:** `log(softmax(z))` katta z da `inf`/`nan` beradi; logsumexp ishlating.
5. **Sonli tekshiruvda ε ni noto'g'ri tanlash** (1e-12 yoki 1e-2): yolg'on "xato" ko'rsatadi. ε≈1e-5…1e-6 ishlating (float64).
6. **ReLU 0 nuqtasida:** hosila aniqlanmagan; kelishuv (0 yoki 1) farq qilsa, sonli tekshiruv shu nuqtada mos kelmaydi.

## 7. Intervyu savollari

1. **Oldinga va teskari rejim farqi nima?** Teskari rejim bitta o'tishda bitta skalyar chiqish uchun barcha kirish gradientini beradi (ko'p parametr, bitta loss — ML uchun ideal). Oldinga rejim bitta kirish uchun barcha chiqish hosilasini beradi.
2. **Nega autograd sonli differensiallashdan yaxshi?** Aniq (kesish xatosi yo'q), tezroq (kirishlar soniga qaramay bitta orqaga o'tish).
3. **Autograd xotirani nega ko'p ishlatadi?** Orqaga o'tish uchun oldinga o'tishdagi oraliq qiymatlar saqlanadi. Yechim: gradient checkpointing.
4. **`loss.backward()` ikki marta chaqirilsa nima bo'ladi?** PyTorch'da grafik birinchi o'tishdan keyin bo'shatiladi (xato), `retain_graph=True` bo'lmasa; `.grad` esa yig'iladi.
5. **Matmul gradienti formulasini keltiring.** Ā = C̄ Bᵀ, B̄ = Aᵀ C̄.

## 8. Mashqlar

1. **(Oson)** `Tensor` ga `sin` amalini qo'shing (hosilasi cos) va sonli gradient bilan tekshiring.
2. **(O'rta)** `softmax` ni alohida amal sifatida yozing (Jacobian-vektor ko'paytmasi: `ā = s ⊙ (v̄ − Σ v̄ s)`) va `torch.softmax` bilan solishtiring.
3. **(Qiyin)** Adam optimizatorini autograd MLP'ga ulang (12-13 dagi NumPy Adam yordamida) va SGD bilan tezligini taqqoslang. Qo'shimcha: `Tensor` ga `max(axis)` qo'shib, max-pooling (CNN) gradientini hosil qiling.

## 9. Xulosa va qo'shimcha manbalar

Autograd = (1) oldinga o'tishda grafikni yozib boramiz, (2) har tugun lokal hosilasini biladi, (3) teskari tartibda zanjir qoidasini qo'llab, gradientlarni **yig'amiz**. Bir xil gradientni torch bilan 1e-16 aniqlikda oldik va tarmoq o'qidi (test aniqligi 0.95).

Qo'shimcha manbalar:
- A. Karpathy, "micrograd" va "The spelled-out intro to neural networks and backpropagation" (video).
- Baydin va b., "Automatic Differentiation in Machine Learning: a Survey" (JMLR, 2018).
- PyTorch hujjatlari: "Autograd mechanics".
