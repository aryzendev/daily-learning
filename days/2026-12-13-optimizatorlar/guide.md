<div class="cover" markdown="1">

# Optimizatorlar: SGD, Momentum, RMSProp, Adam

**Sana:** 2026-12-13 · **Daraja:** boshlang'ich → o'rta · **O'qish vaqti:** ~35 daqiqa

Noldan NumPy'da yozamiz va `torch.optim` bilan solishtiramiz.

</div>

## 1. Kirish

Neyron tarmoqni o'qitishda bizda yo'qotish funksiyasi (loss function) L(w) bor va uning gradienti g = ∇L(w) ni backpropagation beradi. Lekin gradient faqat "qaysi yo'nalishda yo'qotish tez oshadi" degan ma'lumot. **Qadamni qanday tanlash** — bu optimizatorning vazifasi. Real hayotdan misol: tumanli tog'da eng past nuqtani qidiryapsiz, faqat oyog'ingiz ostidagi nishab ko'rinadi. Har qadamda qayerga va qanchalik katta qadam tashlaysiz?

## 2. Intuitsiya

- **SGD:** nishab qayoqqa pastlasa, o'sha tomonga ozgina yur.
- **Momentum:** yuqoridan dumalab tushayotgan to'p kabi — tezlik to'planadi. Tor vodiyda zigzag so'nadi, to'g'ri yo'nalishdagi harakat kuchayadi.
- **Nesterov:** to'p "men keyingi nuqtada qayerda bo'laman" deb oldinga qaraydi va shunga qarab to'g'rilaydi.
- **RMSProp:** gradienti doim katta bo'lgan koordinatada qadamni kichraytiradi, kichik bo'lganida kattalashtiradi — har parametr o'z qadam o'lchamiga ega.
- **Adam:** momentum + RMSProp g'oyalari birgalikda, boshlang'ich qadamlardagi siljishni (bias) tuzatish bilan.

## 3. Matematika

Belgilar: w — parametrlar, g_t — t-qadamdagi gradient, η (lr) — o'qish tezligi, μ — impuls koeffitsiyenti, ε — nolga bo'lishdan saqlovchi kichik son.

```text
SGD:        w ← w − lr · g
Momentum:   v ← μ·v + g ;         w ← w − lr · v
Nesterov:   v ← μ·v + g ;         w ← w − lr · (g + μ·v)
RMSProp:    s ← α·s + (1−α)·g² ;  w ← w − lr · g / (√s + ε)
Adam:       m ← β1·m + (1−β1)·g
            v ← β2·v + (1−β2)·g²
            m̂ = m/(1−β1ᵗ) ,  v̂ = v/(1−β2ᵗ)
            w ← w − lr · m̂ / (√v̂ + ε)
```

Bu yerda g² va √ — koordinata bo'yicha (elementwise) amallar. Standart qiymatlar: μ=0.9, α=0.99, β1=0.9, β2=0.999, ε=1e-8.

**Kichik hisob (Adam, 1-qadam).** g = 3, m = 0.1·3 = 0.3, v = 0.001·9 = 0.009. Tuzatish: m̂ = 0.3/0.1 = 3, v̂ = 0.009/0.001 = 9. Qadam: lr·3/√9 = lr. Ya'ni birinchi qadam gradient kattaligidan qat'i nazar taxminan lr·sign(g) — shuning uchun Adam gradient masshtabiga befarq. Tuzatishsiz m va v nolga yaqin boshlanib qadamni noto'g'ri o'lchagan bo'lardi.

## 4. Bosqichma-bosqich kod

Hamma optimizator bitta interfeys: `step(params, grads)` — massivlarni joyida yangilaydi.

**1-qadam: SGD va Momentum** (`src/optim.py`):
```python
class SGD(Optimizer):
    def _update(self, params, grads):
        for p, g in zip(params, grads):
            p -= self.lr * g

class Momentum(Optimizer):
    def _update(self, params, grads):
        if self.v is None:
            self.v = [np.zeros_like(p) for p in params]
        for p, g, v in zip(params, grads, self.v):
            v *= self.mu
            v += g
            d = g + self.mu * v if self.nesterov else v
            p -= self.lr * d
```
Holat (`v`) birinchi chaqiruvda nollardan yaratiladi. `-=`/`*=` ishlatilgani sababli `params` ro'yxatidagi massivlar o'zgaradi.

**2-qadam: Adam:**
```python
c1 = 1 - self.b1 ** self.t      # bias-tuzatish
c2 = 1 - self.b2 ** self.t
m *= self.b1; m += (1 - self.b1) * g
v *= self.b2; v += (1 - self.b2) * g * g
p -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)
```
`self.t` — `step` har chaqirilganda 1 ga oshadi.

**3-qadam: o'qitish sikli** (`src/mlp.py`): har epoxada ma'lumot aralashtiriladi, mini-batch bo'yicha `loss_and_grads` → `opt.step`. Gradientlar qo'lda backward bilan hisoblanadi (ReLU, softmax+cross-entropy: dL/dlogits = (p−y)/n).

**4-qadam: torch bilan tekshirish** (`tests/test_optim.py`): kvadratik funksiyada 50 qadam bajarib, `np.testing.assert_allclose(..., rtol=1e-6)` bilan solishtiramiz.

## 5. Natijalar va grafiklar

![Trayektoriyalar](figures/trayektoriyalar.png)

Egri vodiyda (minimum (1,1)) oddiy SGD sekin sudraladi (300 qadamdan keyin f≈0.048), Momentum/Nesterov/Adam minimumga yetadi. Momentum vodiy burilishlarida biroz "oshib ketadi" (overshoot) — impulsning odatiy xususiyati. RMSProp oxirida minimum atrofida tebranadi: uning qadami lr bilan cheklangan va gradient kichraysa ham qadam kichrayavermaydi.

![O'qitish egri chiziqlari](figures/oqitish_egri.png)

`digits` ustida 5 ta optimizator ham ~96–97% test aniqligiga yetdi (0.962–0.969). Farq 450 ta test namunasida 1–3 namunaga teng, shuning uchun uni haqiqiy ustunlik deb talqin qilmang. Train loss'da farq aniqroq: Momentum/Nesterov/RMSProp (≈0.003–0.005) SGD'dan (0.038) ancha past.

![LR sezgirligi](figures/lr_sezgirlik.png)

Asosiy saboq: lr=1e-3 da Adam 0.93 aniqlikka, SGD esa 0.27 ga yetadi; SGD uchun mos lr diapazoni torroq va boshqa masshtabda (≈0.1–0.3), Adam uchun 3e-3…3e-2 oralig'i yaxshi. Demak, Adam'ning afzalligi "har doim aniqroq" emas, balki *sozlashga kamroq sezgir*.

## 6. Ko'p uchraydigan xatolar

1. **Bias-tuzatishni unutish** (Adam) — dastlabki qadamlar juda kichik bo'ladi.
2. **Optimizator holatini (v, m) qayta tiklamaslik** — har epoxada yangi optimizator yaratsangiz impuls yo'qoladi.
3. **Gradientni nolga tushirmaslik** — PyTorch'da `zero_grad()` unutilsa gradientlar yig'iladi (bizning NumPy kodda har qadam yangi gradient hisoblanadi).
4. **Bir xil lr'ni hamma optimizatorga berish** — SGD uchun 0.1 yaxshi bo'lsa, Adam uchun 0.1 deyarli buzadi.
5. **Bitta seed va kichik test to'plami bo'yicha xulosa chiqarish** — farq tasodif bo'lishi mumkin; bir nechta seed bilan o'rtacha oling.
6. **Test ma'lumotida normallashtirish statistikasini hisoblash** (data leakage) — faqat train'dan oling.

## 7. Intervyu savollari

1. **Adam nima uchun bias-tuzatish ishlatadi?** m, v nol bilan boshlanadi, shuning uchun dastlabki qadamlarda ular haqiqiy o'rtachadan past baholanadi; 1−βᵗ ga bo'lish buni tuzatadi.
2. **Momentum nima beradi?** Tor vodiylarda ko'ndalang tebranishlarni so'ndiradi, izchil yo'nalishda tezlashtiradi, mini-batch shovqinini silliqlaydi.
3. **SGD va Adam'ning umumlashtirish (generalization) farqi?** Adam tezroq yaqinlashadi, lekin ayrim vazifalarda (masalan, rasm tasniflash) yaxshi sozlangan SGD+momentum yaxshiroq umumlashtirishi mumkin; Transformerlarda esa AdamW odatiy.
4. **Katta lr'da nima bo'ladi?** Yo'qotish tebranadi yoki divergensiyaga ketadi (NaN).
5. **Adam va AdamW farqi?** AdamW weight decay'ni gradientdan ajratib, to'g'ridan-to'g'ri vaznga qo'llaydi (L2-regulyarizatsiyadan farqli).

## 8. Mashqlar

1. **(Oson)** `Momentum` uchun `mu=0` qilib, SGD bilan bir xil natija berishini testda ko'rsating.
2. **(O'rta)** `AdaGrad` (s += g², w −= lr·g/(√s+ε)) ni yozing va `torch.optim.Adagrad` bilan solishtiring.
3. **(Qiyin)** Weight decay'li Adam (AdamW) ni qo'shing, so'ng L2-regulyarizatsiyali Adam bilan farqini `digits`'da bir nechta seed bo'yicha o'lchang.

## 9. Xulosa va qo'shimcha manbalar

Optimizator — gradientni qadamga aylantiruvchi qoida. Momentum yo'nalishni silliqlaydi, RMSProp/Adam har parametr uchun qadamni moslaydi. Amalda: Adam (lr≈1e-3) bilan boshlang, keyin kerak bo'lsa SGD+momentum bilan taqqoslang.

Manbalar: Kingma & Ba, *Adam: A Method for Stochastic Optimization* (arXiv:1412.6980); S. Ruder, *An overview of gradient descent optimization algorithms* (arXiv:1609.04747); PyTorch `torch.optim` hujjatlari.
