<div class="cover" markdown="1">

# k-means klasterlash

**Klassik ML — nazoratsiz o'qitish**

Sana: 2026-12-18 · Daraja: boshlang'ich–o'rta · O'qish vaqti: ~40 daqiqa

</div>

## 1. Kirish
Bizda **yorliqsiz** ma'lumot bor: masalan, do'kon mijozlarining xaridlari. Ularni o'xshashlariga qarab guruhlarga (klasterlarga, clusters) ajratmoqchimiz. Yorliq yo'q, shuning uchun bu nazoratsiz o'qitish (unsupervised learning). k-means — eng oddiy va eng ko'p ishlatiladigan usul.

## 2. Intuitsiya
Tasavvur qiling, xaritada nuqtalar bor va siz k ta "yig'ilish joyi" (markaz) tanlaysiz. Har kim eng yaqin yig'ilish joyiga boradi. Keyin har bir joy o'z odamlarining o'rtasiga ko'chadi. Odamlar yana eng yaqin joyni tanlaydi… Joylar qimirlamay qolguncha takrorlanadi. Mana shu — k-means.

## 3. Matematika
Maqsad — inertia (within-cluster sum of squares) ni kamaytirish:

`J = Σ_i || x_i − μ_(c_i) ||²`

- `x_i` — i-nuqta, `μ_j` — j-klaster markazi, `c_i` — i-nuqtaning klasteri.

Ikki qadam (Lloyd algoritmi):
1. **Tayinlash:** `c_i = argmin_j || x_i − μ_j ||²`
2. **Yangilash:** `μ_j = o'rtacha( x_i : c_i = j )`

Nega J kamayadi? 1-qadam J ni markazlar qotirilganda eng kichik qiladi; 2-qadam esa tayinlash qotirilganda kvadratlar yig'indisini minimallashtiruvchi nuqta aynan o'rtacha ekanidan kamaytiradi. J pastdan 0 bilan chegaralangan va holatlar soni cheklangan, demak algoritm to'xtaydi — lekin **global emas, lokal** minimumda.

Mini misol: 1D nuqtalar {1, 2, 10, 11}, markazlar {1, 10}. Tayinlash: {1,2}→A, {10,11}→B. Yangilash: μ_A=1.5, μ_B=10.5. J = 0.25·2 + 0.25·2 = 1.0. Yana o'zgarmaydi — tugadi.

**k-means++:** birinchi markaz tasodifiy; keyingisi har bir nuqta uchun `D(x)²` (eng yaqin markazgacha masofa kvadrati) ga mutanosib ehtimol bilan tanlanadi — markazlar bir-biridan uzoq bo'ladi.

**Silhouette:** `s = (b − a) / max(a, b)`; `a` — nuqtadan o'z klasteridagi boshqalargacha o'rtacha masofa, `b` — eng yaqin *boshqa* klastergacha o'rtacha masofa. `s` ∈ [−1, 1], 1 ga yaqin — yaxshi.

## 4. Bosqichma-bosqich kod
**1-qadam. Masofalar** (`(x−c)² = x² − 2xc + c²` yordamida, tsiklsiz):
```python
def sqdist(X, C):
    return (X**2).sum(1)[:, None] - 2 * X @ C.T + (C**2).sum(1)[None, :]
```
**2-qadam. k-means++:**
```python
def init_kmeanspp(X, k, rng):
    C = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = np.maximum(sqdist(X, np.array(C)).min(1), 0)
        C.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(C)
```
**3-qadam. Lloyd tsikli:**
```python
lab = sqdist(X, C).argmin(1)            # tayinlash
for j in range(k):
    C[j] = X[lab == j].mean(0)          # yangilash
```
Bo'sh klaster chiqsa, markazni eng uzoq nuqtaga ko'chiramiz. Yaqinlashuv: markazlar siljishi `tol` dan kichik bo'lsa to'xtaymiz.

**4-qadam. n_init:** algoritmni turli boshlanishlar bilan bir necha marta ishlatib, eng kichik inertia'li natijani olamiz.

**5-qadam. Silhouette:** to'liq masofalar matritsasidan har nuqta uchun `a` va `b` hisoblanadi (kod: `src/kmeans.py`).

## 5. Natijalar va grafiklar
Sintetik 4 klasterli ma'lumotda noldan yozilgan kod scikit-learn bilan **bir xil** natija berdi: inertia 986.298, silhouette 0.8301, ARI = 1.0.

![Klasterlar va inertia kamayishi](figures/klasterlar.png)

Inertia har iteratsiyada kamayadi (monoton) va bir necha qadamda to'xtaydi.

![Tirsak va silhouette](figures/tirsak_silhouette.png)

Tirsak egri chiziqda k=4 atrofida burilish; silhouette k=4 da maksimum (0.83).

![Boshlang'ich tanlovlar](figures/init_solishtirish.png)

100 ta bitta-urinishda tasodifiy boshlanishning 49% i yomon lokal minimumda qoldi (eng yomoni inertia 27333), k-means++ da bu 6% (eng yomoni 5058).

![Oy shakli](figures/oy_shakli.png)

Oy shaklida k-means to'g'ri chiziq bilan bo'ladi, ARI atigi 0.27. Sabab: Evklid masofasi va markaz — sferik klasterlarni faraz qiladi.

## 6. Ko'p uchraydigan xatolar
- **Masshtabni normallashtirmaslik:** katta qiymatli belgi masofani "yutib yuboradi". Avval `StandardScaler`.
- **Bitta boshlanish bilan qanoatlanish:** lokal minimum. `n_init` > 1 va k-means++.
- **Inertia bilan k tanlash:** inertia k oshgani sayin doim kamayadi (k=n da 0). Tirsak/silhouette ishlating.
- **Sferik bo'lmagan klasterlarga qo'llash:** oy, halqa shakllarida DBSCAN yoki spectral clustering.
- **Kategorik belgilar:** o'rtacha ma'nosiz bo'ladi.

## 7. Intervyu savollari
1. *k-means nimani minimallashtiradi?* — Klaster ichidagi kvadrat masofalar yig'indisi (inertia).
2. *Nega algoritm albatta to'xtaydi, lekin global optimumni kafolatlamaydi?* — Har qadamda J kamaymaydi va tayinlashlar soni cheklangan; lekin masala NP-qiyin, lokal minimum mumkin.
3. *k-means++ nimani yaxshilaydi?* — Boshlang'ich markazlarni uzoq tanlab, lokal minimum xavfini va iteratsiyalarni kamaytiradi (O(log k) taxminiy kafolat).
4. *k ni qanday tanlaysiz?* — Tirsak, silhouette, domen bilimi, barqarorlik tekshiruvi.
5. *k-means qachon ishlamaydi?* — Nosferik, har xil zichlik/o'lchamli klasterlar, outlier'lar, masshtabsiz belgilar.

## 8. Mashqlar
1. (Oson) `n_init=1` bilan `random` va `kmeans++` ni 200 marta sinab, yaxshi yechim ulushini o'zingiz hisoblang.
2. (O'rta) Markazni o'rtacha o'rniga medoid (haqiqiy nuqta) qilib k-medoids yozing va outlier'li ma'lumotda taqqoslang.
3. (Qiyin) Mini-batch k-means'ni yozing va to'liq k-means bilan tezlik/inertia'ni solishtiring.

## 9. Xulosa va manbalar
k-means oddiy, tez va kuchli boshlang'ich nuqta, ammo boshlanishga sezgir va faqat sferik klasterlarni topadi. Har doim k-means++, `n_init`, masshtablash va silhouette'ni qo'llang.

Manbalar: Arthur & Vassilvitskii, "k-means++: The Advantages of Careful Seeding" (2007); scikit-learn hujjatlari — Clustering bo'limi.
