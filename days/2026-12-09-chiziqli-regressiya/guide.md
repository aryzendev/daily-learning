<div class="cover" markdown="1">

# Chiziqli regressiya: noldan yozamiz

**Sana:** 2026-12-09 · **Daraja:** boshlang'ich → o'rta · **O'qish vaqti:** ~35 daqiqa

NumPy, normal tenglama, gradient tushish va Ridge

</div>

## 1. Kirish

Uyning maydoniga qarab narxini taxmin qilmoqchimiz. Bizda o'tgan sotuvlar bor: (maydon, narx). Yangi uy uchun narxni qanday topamiz? Eng oddiy javob — nuqtalar orasidan **to'g'ri chiziq** o'tkazish. Bu **chiziqli regressiya (linear regression)**. Bugun biz uni 3 usulda yozamiz va scikit-learn bilan solishtiramiz. Ma'lumot: diabetes to'plami (442 bemor, 10 belgi, maqsad — kasallik ko'rsatkichi).

## 2. Intuitsiya

Chiziq ko'p bo'lishi mumkin. "Eng yaxshisi" — nuqtalarga eng yaqini, ya'ni xatolarining kvadratlari yig'indisi eng kichigi. Buni topishning ikki yo'li bor:
1. **To'g'ridan-to'g'ri formula** (normal tenglama) — bitta hisob bilan javob.
2. **Tog'dan tushish** (gradient tushish) — xatoni kamaytiradigan tomonga kichik qadamlar bilan yurish. Katta modellarda (neyron to'rlar) faqat shu usul ishlaydi.

Agar belgilar bir-biriga o'xshash bo'lsa, model "ortiqcha moslashib" ketadi (overfitting). **Ridge** katta koeffitsiyentlarni jazolab, buni jilovlaydi.

## 3. Matematika

- Model: `ŷ = w₀ + w₁x₁ + … + w_d x_d = A·w`, bu yerda A — birlar ustuni qo'shilgan X matritsasi (n×(d+1)), w — vazn vektori, w₀ — bias.
- Yo'qotish (loss): `L(w) = (1/2n) · Σ (ŷᵢ − yᵢ)²` (MSE/2).
- Gradient: `∇L = (1/n) · Aᵀ(A·w − y)`.
- Gradient tushish: `w ← w − η · ∇L`, η — o'rganish tezligi (learning rate).
- Normal tenglama (∇L = 0 dan): `AᵀA · w = Aᵀy`.
- Ridge: `L(w) = (1/2n)Σ(ŷ−y)² + (α/2)·‖w‖²` → `(AᵀA + nαR) w = Aᵀy`, R — bias'ga tegmaydigan birlik matritsa.

**Kichik misol.** Nuqtalar (1,2), (2,4), (3,6). Bias'siz w = Σxy/Σx² = (2+8+18)/(1+4+9) = 2. Demak ŷ = 2x, xato 0.

## 4. Bosqichma-bosqich kod

**1-qadam. Bias ustuni.** Birlar ustunini qo'shamiz, shunda w₀ ham boshqa vaznlar kabi o'rganiladi:
```python
def bias_qosh(X):
    return np.hstack([np.ones((X.shape[0], 1)), X])
```
**2-qadam. Standartlash.** O'rtacha va og'ishni faqat train'dan olamiz:
```python
class Standartlash:
    def fit(self, X):
        self.mu = X.mean(axis=0); self.sigma = X.std(axis=0) + 1e-12; return self
    def transform(self, X): return (X - self.mu) / self.sigma
```
**3-qadam. Normal tenglama.** Matritsani teskarilamay, `solve` bilan yechamiz (barqarorroq):
```python
w = np.linalg.solve(A.T @ A + n * R, A.T @ y)
```
**4-qadam. Gradient tushish.**
```python
self.w = np.zeros(d)
for _ in range(self.epochs):
    xato = A @ self.w - y
    self.loss_tarixi.append(0.5 * np.mean(xato ** 2))
    grad = A.T @ xato / n + R @ self.w
    self.w -= self.lr * grad
```
**5-qadam. Baholash.** `mse = mean((y−ŷ)²)`, `R² = 1 − Σ(y−ŷ)² / Σ(y−ȳ)²`.

## 5. Natijalar va grafiklar

| Model | Test MSE | R² |
|---|---|---|
| Normal tenglama (noldan) | 2848.31 | 0.4849 |
| sklearn LinearRegression | 2848.31 | 0.4849 |
| Gradient tushish | 2843.01 | 0.4859 |
| Ridge α=0.1 (noldan = sklearn) | 2814.77 | 0.4910 |

Noldan yozilgan va sklearn koeffitsiyentlari ~1e-12 aniqlikda mos keldi.

![Yo'qotish](figures/loss_egri.png)

*Yo'qotish tez kamayadi, so'ng sekinlashadi — korrelyatsiyalangan belgilar tufayli "tor vodiy".* Shu sababli 1000 epochdan keyin ham gradient tushish vaznlari normal tenglamadan maks. 15.8 ga farq qiladi, lekin test xatosi deyarli bir xil.

![Chiziq](figures/chiziq.png)

*Bitta belgi (BMI) bo'yicha chiziq: tendensiya to'g'ri, ammo sochilish katta.*

![Ridge](figures/ridge.png)

*α oshgani sari koeffitsiyentlar nolga qisqaradi. Test MSE kichik α da biroz yaxshilanadi, katta α da yomonlashadi (underfitting).*

![Bashorat](figures/bashorat.png)

*Nuqtalar qizil diagonal atrofida — R²≈0.48: model tendensiyani tutadi, lekin ma'lumotning yarmini tushuntirmaydi.*

## 6. Ko'p uchraydigan xatolar

- **Data leakage:** standartlashni butun ma'lumotda o'rganish. To'g'risi — faqat train'da.
- **Bias ustunini unutish:** chiziq koordinata boshidan o'tishga majbur bo'ladi.
- **Katta lr:** yo'qotish kamayish o'rniga o'sadi (divergensiya).
- **Belgilarni standartlamay GD ishlatish:** konvergensiya juda sekin.
- **`inv` ishlatish:** XᵀX deyarli singulyar bo'lsa beqaror; `solve` yoki Ridge afzal.
- **Bias'ni regulyarizatsiya qilish:** w₀ jazolanmaydi.

## 7. Intervyu savollari

1. *Normal tenglama qachon ishlamaydi?* XᵀX singulyar (belgilar chiziqli bog'liq) yoki d juda katta bo'lsa (hisob O(d³)).
2. *Ridge va Lasso farqi?* Ridge (L2) koeffitsiyentlarni qisqartiradi, Lasso (L1) ba'zilarini aniq nolga aylantiradi (belgi tanlash).
3. *Nima uchun GD'da belgilarni standartlaymiz?* Masshtablar har xil bo'lsa yo'qotish sirti cho'ziq bo'lib, lr tanlash qiyinlashadi.
4. *R² manfiy bo'lishi mumkinmi?* Ha — model o'rtachani bashorat qilishdan ham yomon bo'lsa.
5. *Bias-variance'da Ridge nima qiladi?* Biasni biroz oshirib, variance'ni kamaytiradi.

## 8. Mashqlar

1. **(Oson)** `run.py` da `lr` ni 0.01, 0.1, 1.5 qilib sinab, loss egri chizig'ini solishtiring. Nima bo'ladi?
2. **(O'rta)** Gradient tushishga erta to'xtash (early stopping) qo'shing: loss o'zgarishi 1e-8 dan kichik bo'lsa to'xtating.
3. **(Qiyin)** Lasso'ni koordinatali tushish (coordinate descent) bilan yozing va sklearn `Lasso` bilan solishtiring. Polinomial belgilar (x, x², x³) qo'shib overfitting'ni ko'rsating.

## 9. Xulosa va manbalar

Chiziqli regressiya — ML'ning "salom dunyo"si. Normal tenglama aniq javob beradi, gradient tushish esa kattalashadigan usul; Ridge esa barqarorlik beradi. Ertaga shu gradient g'oyasini ko'p qatlamli neyron to'rga (backpropagation) ko'chiramiz.

Manbalar: scikit-learn hujjatlari (Linear Models bo'limi); Hastie, Tibshirani, Friedman — *The Elements of Statistical Learning*, 3-bob.
