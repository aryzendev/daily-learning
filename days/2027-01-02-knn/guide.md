<div class="cover" markdown="1">

# k eng yaqin qo'shni (k-NN) va KD-daraxt

**Sana:** 2027-01-02 · **Daraja:** boshlang'ich–o'rta · **O'qish vaqti:** ~35 daqiqa

NumPy'da noldan, scikit-learn bilan solishtirilgan

</div>

## 1. Kirish

Yangi mijoz kelganda, bank unga "eng o'xshash 5 ta eski mijoz" kimligini ko'rib, ularning ko'pchiligi qarzni qaytarganmi — shuni qaraydi. Spotify ham "shu qo'shiqqa eng o'xshash qo'shiqlar"ni shunday topadi. Bu **k-NN** (k nearest neighbors, k eng yaqin qo'shni) g'oyasi. U hech qanday parametr o'rganmaydi; butun o'quv to'plamini xotirada saqlaydi.

## 2. Intuitsiya

Yangi nuqta atrofiga qarang: unga eng yaqin k ta nuqta qaysi sinfga tegishli? Ko'pchilik qaysi sinfda bo'lsa — bashorat shu. Ikki savol muhim:

- **k nechta bo'lsin?** k=1 — har bir shovqinni yodlaydi (overfitting); k juda katta — hamma narsani ko'pchilik sinfga aylantiradi (underfitting).
- **"Yaqin" nima degani?** Masofa belgilar shkalasiga bog'liq. Agar bir belgi 0–1 oralig'ida, boshqasi 0–1000 oralig'ida bo'lsa, masofani faqat ikkinchisi belgilaydi.

## 3. Matematika

Evklid masofasi: `d(a, b) = sqrt( Σ_j (a_j − b_j)² )`. Manhattan: `Σ_j |a_j − b_j|`. Kosinus: `1 − (a·b)/(‖a‖‖b‖)`.

Bashorat: `ŷ(x) = argmax_c Σ_{i ∈ N_k(x)} w_i · [y_i = c]`, bu yerda `N_k(x)` — x ning k ta eng yaqin qo'shnisi, `[·]` — shart to'g'ri bo'lsa 1. Bir xil ovozda `w_i = 1`; vaznli ovozda `w_i = 1/d_i` (yaqin qo'shni kuchliroq ovoz beradi).

**Tez masofa hisoblash:** `‖a−b‖² = ‖a‖² + ‖b‖² − 2 a·b`. Bu butun masofa matritsasini bitta matritsa ko'paytmasi bilan beradi (tsiklsiz).

**Kichik misol.** Qo'shnilar masofalari 1, 2, 4; sinflari A, B, B. Bir xil ovoz: B (2 ta) g'olib. Vaznli: A = 1/1 = 1.0, B = 1/2 + 1/4 = 0.75 → A g'olib. Vazn natijani o'zgartirdi.

**KD-daraxt:** nuqtalarni eng keng o'lchov bo'yicha medianada ikkiga bo'lamiz, rekursiv. Qidiruvda avval so'rov nuqtasi tushadigan shoxni ko'ramiz; boshqa shoxni faqat bo'luvchi gipertekislikkacha masofa hozirgi k-chi eng yaqin qo'shnigacha masofadan kichik bo'lsa ko'ramiz — qolganlarini **kesib tashlaymiz (pruning)**.

## 4. Bosqichma-bosqich kod

**1-qadam. Masofa matritsasi** (vektorlashtirilgan, yaxlitlash xatosidan manfiy chiqmasligi uchun `maximum`):

```python
d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
D = np.sqrt(np.maximum(d2, 0.0))
```

**2-qadam. k ta eng yaqinni tanlash.** To'liq saralash o'rniga `argpartition` (O(n)), keyin faqat k tasini saralaymiz:

```python
idx = np.argpartition(D, k - 1, axis=1)[:, :k]
```

**3-qadam. Ovoz berish.** Har sinf uchun vaznlar yig'indisi, so'ng normallashtirish — bu `predict_proba`:

```python
w = 1.0 / np.maximum(d, 1e-12) if weights == "distance" else np.ones_like(d)
P[:, c] = (w * (y_[idx] == c)).sum(1)
P /= P.sum(1, keepdims=True)
```

**4-qadam. KD-daraxt qurish.** Eng keng o'lchov bo'yicha saralab, o'rtadan bo'lamiz; kichik guruh (≤16) — barg:

```python
dim = int(np.argmax(pts.max(0) - pts.min(0)))
order = idx[np.argsort(pts[:, dim])]
mid = len(order) // 2
```

**5-qadam. Qidiruv va kesib tashlash.** Max-heap'da hozirgi eng yaxshi k ta saqlanadi:

```python
visit(near)
if len(heap) < k or abs(diff) < -heap[0][0]:
    visit(far)
```

## 5. Natijalar va grafiklar

**Shkala va k tanlash (wine).** Standartlashtirilgan belgilarda CV aniqligi ~0.97, xom belgilarda ~0.70–0.75. Test: 0.963 vs 0.648.

![Wine: k va shkala](figures/wine_k_shkala.png)

**Qaror chegarasi.** k=1 da chegara chalkash "orollar"ga ega (train 1.00, test 0.892); k=15 silliq (test 0.900); k=100 da chegara haddan tashqari tekis, train ham 0.783 ga tushadi — underfitting. k=1 va k=15 test farqi juda kichik (1 ta namuna) — shuning uchun k ni CV bilan tanlash kerak, bitta test bo'linishiga ishonmaslik.

![Qaror chegarasi](figures/qaror_chegarasi.png)

**O'lchov la'nati.** Ikki foydali belgiga shovqin belgilar qo'shdik. Aniqlik 0.933 dan 0.622 gacha tushdi, chunki yuqori o'lchovda eng yaqin va eng uzoq nuqta orasidagi farq yo'qoladi: nisbiy kontrast 52.7 dan 0.26 gacha. "Yaqin" tushunchasi ma'nosini yo'qotadi.

![O'lchov la'nati](figures/olchov_lanati.png)

**KD-daraxt.** 2 o'lchovda nuqtalarning atigi 0.7% iga teginiladi, 8 o'lchovda 48%, 12 o'lchovda 94%. O'lchov ortganda kesib tashlash ishlamay qoladi.

![KD-daraxt](figures/kdtree_ulush.png)

**Noldan yozilgan va sklearn:** barcha (k, vazn) uchun bashoratlar bir xil, ehtimollar farqi < 1e-9; KD-daraxt natijasi sklearn KDTree bilan bir xil.

## 6. Ko'p uchraydigan xatolar

1. **Standartlashtirmaslik.** Wine'da test aniqligi 0.963 o'rniga 0.648.
2. **Ma'lumot sizishi (data leakage).** Scaler'ni butun ma'lumotga fit qilib, keyin CV qilish. To'g'risi: scaler har fold ichida faqat train'da fit qilinadi (`run.py` shunday).
3. **k ni test to'plamida tanlash.** Buning uchun validatsiya/CV ishlating.
4. **Kategorik belgilarni raqam sifatida berish** (masalan, shahar kodi) — masofa ma'nosiz bo'ladi.
5. **Ko'p shovqinli belgilar.** Belgilarni tanlash yoki PCA bilan o'lchovni kamaytiring.
6. **Juft k va teng ovoz** ikki sinfli masalada: tenglikni buzish qoidasi kerak (toq k tanlash oson yo'l).

## 7. Intervyu savollari

**1. k-NN nima uchun "dangasa" deyiladi?** Fit paytida hech narsa o'rganilmaydi, faqat ma'lumot saqlanadi; barcha hisob bashorat vaqtida bo'ladi (har so'rov O(N·d) brute-force).

**2. k ortsa bias va dispersiya qanday o'zgaradi?** Bias ortadi, dispersiya kamayadi. k=1 — past bias, yuqori dispersiya.

**3. Nega belgilarni standartlashtirish kerak?** Masofa katta shkalali belgi tomonidan belgilanadi; boshqa belgilar e'tiborsiz qoladi.

**4. O'lchov la'nati nima?** Yuqori o'lchovda nuqtalar orasidagi masofalar bir-biriga o'xshab qoladi va "eng yaqin qo'shni" ma'nosini yo'qotadi; KD-daraxt ham samarasiz bo'ladi.

**5. Katta ma'lumotda k-NN qanday tezlashtiriladi?** KD-/ball-daraxt (past o'lchov), taxminiy qidiruv (HNSW, LSH), o'lchovni kamaytirish.

## 8. Mashqlar

1. **(Oson)** `predict_proba` ni `weights="distance"` uchun qo'lda 3 ta qo'shnilik misolda hisoblang va kod bilan solishtiring.
2. **(O'rta)** k-NN **regressiya** versiyasini yozing (qo'shnilar o'rtachasi) va `KNeighborsRegressor` bilan solishtiring.
3. **(Qiyin)** KD-daraxtga `leaf_size` ni o'zgartirib, ko'rilgan masofalar ulushi va vaqt grafigini chizing. Qaysi qiymat optimal?

## 9. Xulosa va qo'shimcha manbalar

k-NN oddiy, lekin uch saboq beradi: (1) masofa shkalaga bog'liq; (2) k — murakkablik tugmasi, uni CV bilan tanlang; (3) yuqori o'lchovda yaqinlik tushunchasi buziladi. Bugungi tajribalar har birini raqamlar bilan tasdiqladi.

Manbalar: scikit-learn hujjatlari (Nearest Neighbors bo'limi); Hastie, Tibshirani, Friedman — *The Elements of Statistical Learning*, 13-bob; Bentley (1975), KD-daraxt maqolasi.
