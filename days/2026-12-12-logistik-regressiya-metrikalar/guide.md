<div class="cover" markdown="1">

# Logistik regressiya va klassifikatsiya metrikalari

**Sana:** 2026-12-12 · **Daraja:** boshlang'ich → o'rta · **O'qish vaqti:** ~40 daqiqa

NumPy'da noldan: sigmoid, yo'qotish, gradient tushish, Nyuton usuli, precision / recall / F1 / ROC-AUC

</div>

## 1. Kirish

Chiziqli regressiya **son** bashorat qiladi (uy narxi). Ko'p real vazifada esa **sinf** kerak: xat spammi yoki yo'qmi,
o'simta yaxshi yoki yomon sifatlimi, tranzaksiya firibgarlikmi. Bunday vazifa *ikkilik klassifikatsiya (binary classification)* deyiladi.
Biz Wisconsin ko'krak bezi o'simtalari ma'lumotida (569 namuna, 30 belgi) o'simta sifatli (1) yoki yomon sifatli (0) ekanini bashorat qilamiz.
Ikkinchi qismda esa 2% namuna musbat bo'lgan nomutanosib ma'lumotda nega "aniqlik" aldashini ko'ramiz.

## 2. Intuitsiya

Avval belgilarning oddiy chiziqli kombinatsiyasini hisoblaymiz: `z = w·x + b`. Bu son −∞ dan +∞ gacha bo'lishi mumkin.
Uni ehtimolga aylantirish uchun "yassilovchi" S-shakldagi funksiya — *sigmoid* — dan o'tkazamiz: katta musbat `z` → 1 ga yaqin,
katta manfiy `z` → 0 ga yaqin, `z = 0` → 0.5. Model "bu namuna 1-sinfga tegishli ehtimoli 0.93" deydi.
O'qitish — modelning to'g'ri javobga bergan ehtimolini oshiradigan `w` va `b` ni topish. Qaror chegarasi (decision boundary) — chiziq (yoki tekislik), `z = 0` bo'lgan joy.

Metrikalar esa boshqa savolga javob beradi: model qancha *yaxshi*? Bitta raqam (accuracy) yetarli emas, chunki xatolar turlicha:
sog'lom odamni kasal deyish (FP) va kasalni o'tkazib yuborish (FN) narxi har xil.

## 3. Matematika

- Model: `p = σ(z)`, `z = w·x + b`, `σ(z) = 1 / (1 + e^(−z))`. Bu yerda `p` — 1-sinf ehtimoli, `w` — og'irliklar, `b` — siljish (bias).
- Yo'qotish (binary cross-entropy): `L = −(1/n) Σ [ y·ln p + (1−y)·ln(1−p) ]` + `(λ/2)·‖w‖²`. `y` ∈ {0,1} — haqiqiy sinf, `λ` — L2 regulyarizatsiya kuchi.
  Bu — Bernulli taqsimoti uchun manfiy log-ehtimol (maximum likelihood).
- Gradient: `∂L/∂w = (1/n) Xᵀ(p − y) + λw`, `∂L/∂b = mean(p − y)`. Chiziqli regressiyadagi bilan bir xil shakl: "bashorat − haqiqat" xatosi belgilarga ko'paytiriladi.
- Gradient tushish: `w ← w − η·∂L/∂w` (`η` — o'rganish tezligi, learning rate).
- Nyuton usuli: `θ ← θ − H⁻¹ g`, bunda `H = (1/n) Xᵀ diag(p(1−p)) X + λI` — Hessian (ikkinchi hosilalar matritsasi). Yo'qotish qavariq (convex) bo'lgani uchun 5–10 qadamda yaqinlashadi.

**Kichik misol.** `w = 2, b = −1, x = 1` → `z = 1`, `p = σ(1) ≈ 0.731`. Agar `y = 1` bo'lsa, yo'qotish `−ln 0.731 ≈ 0.313`, gradient `(p − y)·x = −0.269` — manfiy, demak `w` ni oshirish kerak.

**Metrikalar** (TP — to'g'ri musbat, FP — yolg'on musbat, FN — o'tkazib yuborilgan, TN — to'g'ri manfiy):

- accuracy = (TP + TN) / (hammasi)
- precision = TP / (TP + FP) — "musbat dedim, qanchasi haqiqatan musbat"
- recall = TP / (TP + FN) — "haqiqiy musbatlarning qanchasini topdim"
- F1 = 2·P·R / (P + R) — ikkalasining garmonik o'rtachasi
- ROC egri chizig'i: har chegara uchun TPR = recall va FPR = FP / (FP + TN). AUC — uning ostidagi yuza = ehtimol, tasodifiy musbat namunaning bali tasodifiy manfiynikidan yuqori bo'lishi.

## 4. Bosqichma-bosqich kod

Barcha kod `src/logreg.py` da. **1-qadam — barqaror sigmoid:** katta manfiy `z` da `e^(−z)` overflow beradi, shuning uchun ishorasiga qarab ikki xil yozamiz.

```python
def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out
```

**2-qadam — standartlash faqat train statistikasi bilan** (test ma'lumotidan o'rtacha/std olinsa — ma'lumot sizishi):

```python
def standartlash(X_train, X_test):
    mu, sd = X_train.mean(0), X_train.std(0)
    sd[sd == 0] = 1.0
    return (X_train - mu) / sd, (X_test - mu) / sd
```

**3-qadam — yo'qotish va gradient** (`1e-12` — `log(0)` dan saqlaydi):

```python
def loss(w, b, X, y, lam=0.0):
    p = sigmoid(X @ w + b)
    bce = -np.mean(y*np.log(p+1e-12) + (1-y)*np.log(1-p+1e-12))
    return bce + 0.5*lam*np.sum(w**2)

def gradient(w, b, X, y, lam=0.0):
    r = sigmoid(X @ w + b) - y
    return X.T @ r / len(y) + lam*w, r.mean()
```

**4-qadam — gradient tushish sikli:** nol bilan boshlaymiz (qavariq masalada bu xavfsiz) va har qadamda gradientga qarshi yuramiz.

```python
self.w, self.b = np.zeros(X.shape[1]), 0.0
for _ in range(self.n_iter):
    gw, gb = gradient(self.w, self.b, X, y, self.lam)
    self.w -= self.lr * gw
    self.b -= self.lr * gb
```

**5-qadam — Nyuton usuli:** bias uchun ustun qo'shamiz va chiziqli tizimni yechamiz (matritsani teskari qilish o'rniga `solve`).

```python
p = sigmoid(Xa @ theta)
g = Xa.T @ (p - y) / n + reg @ theta
H = (Xa * (p*(1-p))[:, None]).T @ Xa / n + reg
theta -= np.linalg.solve(H, g)
```

**6-qadam — metrikalar.** Chalkashlik matritsasidan hammasi kelib chiqadi; AUC'ni juftliklarni solishtirib hisoblaymiz (teng ballar — 1/2):

```python
def roc_auc(y, score):
    pos, neg = score[y == 1], score[y == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return (gt + 0.5*eq) / (len(pos)*len(neg))
```

## 5. Natijalar va grafiklar

Test to'plami (171 namuna), `λ = 0.01`:

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| GD (noldan) | 0.9825 | 0.9815 | 0.9907 | 0.9860 | 0.9969 |
| Nyuton (noldan) | 0.9825 | 0.9815 | 0.9907 | 0.9860 | 0.9969 |
| scikit-learn | 0.9825 | 0.9815 | 0.9907 | 0.9860 | 0.9969 |

Og'irliklar farqi sklearn bilan: GD — 3·10⁻⁶, Nyuton — 3·10⁻⁷. Ya'ni bizning kod aynan o'sha maqsad funksiyasini minimallashtiradi
(sklearn'da `C = 1/(λ·n)`).

![Yo'qotish va ROC](figures/yoqotish_roc.png)

*Chapda:* Nyuton ~6 qadamda tekislanadi, GD esa minglab qadam talab qiladi (ikkala o'q logarifmik). *O'ngda:* ROC chap-yuqori burchakka yopishgan, AUC = 0.997; noldan va sklearn egri chiziqlari ustma-ust tushadi.

![Chalkashlik matritsasi](figures/chalkashlik.png)

*Chalkashlik matritsasi:* 171 namunadan atigi 3 ta xato.

![Chegara tanlovi](figures/chegara.png)

*Chegara:* chegara oshgani sari precision o'sadi, recall tushadi. Kasallikni o'tkazib yuborish qimmat bo'lsa, chegarani pasaytiramiz.

**Nomutanosib ma'lumot (2% musbat):**

| Qaror qoidasi | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| har doim "0" | 0.980 | 0.000 | 0.000 | 0.000 |
| model, t = 0.5 | 0.981 | 1.000 | 0.056 | 0.105 |
| model, t = 0.1 | 0.974 | 0.391 | 0.500 | 0.439 |

![Accuracy tuzog'i](figures/nomutanosib.png)

"Har doim 0" 98% aniqlikka ega, lekin bitta musbatni ham topmaydi. Chegarani 0.1 ga tushirganda accuracy biroz kamaydi, lekin recall 0.06 dan 0.50 ga o'sdi.
Eslatma: bu sintetik va juda kichik musbat sinf (~18 ta), shuning uchun AUC = 0.79 va raqamlar shovqinli — xulosa sifat jihatidan to'g'ri, aniq qiymatlar emas.

## 6. Ko'p uchraydigan xatolar

- **Ma'lumot sizishi (data leakage):** butun to'plam bo'yicha standartlash, so'ng bo'lish. To'g'risi — avval bo'lish, statistikani faqat train'dan olish.
- **Faqat accuracy'ga qarash** nomutanosib sinflarda. Precision/recall/F1, PR-egri chiziq yoki AUC'ni ham ko'ring.
- **Belgilarni normallashtirmaslik:** GD sekin yaqinlashadi yoki uzoqlashadi, regulyarizatsiya belgilar masshtabiga bog'liq bo'lib qoladi.
- **Barqaror bo'lmagan sigmoid / `log(0)`:** overflow va `nan`. Yechim — ikki shoxli sigmoid va kichik `eps`.
- **Chegarani 0.5 da qotirib qo'yish.** 0.5 — ixtiyoriy tanlov; uni validatsiya to'plamida va xato narxiga qarab tanlang (test'da emas!).
- **To'liq ajraladigan ma'lumotda** regulyarizatsiyasiz og'irliklar cheksizga ketadi (Nyuton buziladi) — shuning uchun kichik `λ` qo'ydik.

## 7. Intervyu savollari

1. **Nima uchun logistik regressiyada MSE emas, cross-entropy ishlatiladi?** Cross-entropy — Bernulli maksimal ehtimolidan kelib chiqadi, `w` bo'yicha qavariq; MSE + sigmoid qavariq emas va to'yingan hududda gradienti yo'qoladi.
2. **Precision va recall farqi? Qachon qaysi biri muhim?** Precision — musbat deganlarimizning to'g'riligi (spam filtrida muhim: oddiy xat yo'qolmasin). Recall — haqiqiy musbatlarni topish (saraton skriningida muhim).
3. **ROC-AUC nimani bildiradi?** Tasodifiy musbat namuna tasodifiy manfiydan yuqori ball olish ehtimolini; chegaraga bog'liq emas. Kuchli nomutanosiblikda PR-AUC ma'lumotliroq.
4. **Nyuton usuli nega tezroq, kamchiligi?** Egrilikni (Hessian) hisobga oladi; kvadratik yaqinlashadi. Lekin `d×d` matritsani yechish `O(d³)` — belgilar ko'p bo'lsa qimmat.
5. **L2 regulyarizatsiya nima qiladi?** Og'irliklarni nolga tortadi, variance'ni kamaytiradi (kechagi bias-variance mavzusi), ajraladigan ma'lumotda yechimni cheklaydi.

## 8. Mashqlar

1. **(Oson)** `run.py` da `lr` ni 0.01, 0.5, 5 qilib sinang va yo'qotish egri chizig'ini solishtiring. Nima uchun juda katta `lr` buziladi?
2. **(O'rta)** Validatsiya to'plamida F1 ni maksimallashtiradigan chegarani toping, so'ng test'da baholang. Natija 0.5 chegaradan nima bilan farq qiladi?
3. **(Qiyin)** Ko'p sinfli (softmax) logistik regressiyani yozing (`load_iris`), gradientni sonli gradient bilan tekshiring va sklearn bilan solishtiring. Maslahat: gradient yana `Xᵀ(P − Y)/n` shaklida.

## 9. Xulosa va qo'shimcha manbalar

Logistik regressiya = chiziqli model + sigmoid + cross-entropy. Gradienti "bashorat − haqiqat" ko'rinishida, qavariq bo'lgani uchun GD va Nyuton ishonchli ishlaydi.
Modelni baholash uchun esa bitta emas, bir nechta metrika va to'g'ri chegara kerak.
Manbalar: scikit-learn hujjatlari ("Logistic regression", "Model evaluation"); Hastie, Tibshirani, Friedman — *The Elements of Statistical Learning*, 4-bob;
Fawcett (2006), "An introduction to ROC analysis".
