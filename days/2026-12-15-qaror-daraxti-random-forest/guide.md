<div class="cover">

# Qaror daraxti va Random Forest — noldan

**Sana:** 2026-12-15 · **Daraja:** o'rta · **O'qish vaqti:** ~40 daqiqa

Klassik ML, NumPy bilan noldan amalga oshirish

</div>

## 1. Kirish

Bank mijozga kredit berish-bermaslikni hal qilmoqchi. Qoidalar shunday bo'lishi mumkin: "daromad > 5 mln bo'lsa va qarz < 2 mln bo'lsa — beramiz". Qaror daraxti (decision tree) aynan shunday **"agar–unda" qoidalar ketma-ketligini ma'lumotdan o'zi o'rganadi**. Random forest esa ko'p daraxtlarni o'qitib, ularning ovozini o'rtalaydi va barqarorroq natija beradi. Daraxtlar belgilarni normallashtirishni talab qilmaydi, chiziqli bo'lmagan bog'liqliklarni ushlaydi va izohlash oson.

## 2. Intuitsiya

"20 savol" o'yinini eslang: har savol (masalan, "x₁ ≤ 0.4 mi?") ma'lumotni ikkiga bo'ladi. Yaxshi savol — javobdan keyin guruhlar **ko'proq bir sinfga mansub** bo'lib qoladigan savol. Daraxt har qadamda eng yaxshi savolni ochko'zlik bilan (greedy) tanlaydi, guruhlar toza bo'lguncha yoki to'xtatish sharti bajarilguncha davom etadi.

Muammo: cheksiz o'stirilgan daraxt o'quv ma'lumotini **yodlab oladi** (overfitting) — u shovqinni ham o'rganadi. Yechim: ko'p turlicha daraxt o'qitib, ularni o'rtalash. Turli daraxtlarning xatolari bir-birini qisman bekor qiladi (variance kamayadi).

## 3. Matematika

Tugundagi sinf ulushlari p_k bo'lsin (k — sinf raqami).

- **Gini aralashmasi:** `G = 1 − Σ_k p_k²`. Sof tugun (bitta sinf) uchun G = 0; ikki sinf teng bo'lsa G = 0.5.
- **Bo'linish sifati:** n ta nuqtani chap (n_L) va o'ng (n_R) ga bo'lsak,
  `G_bo'lingan = (n_L/n)·G_L + (n_R/n)·G_R`, **yutuq (gain)** = `G_ota − G_bo'lingan`. Eng katta yutuqli (belgi j, chegara t) tanlanadi; qoida: `x_j ≤ t` → chapga.
- **Kichik misol:** y = [0,0,0,1,1,1], x = [1,2,3,10,11,12]. Ota G = 0.5. Chegara t = 6.5 → ikkala tomon sof, G_bo'lingan = 0, gain = 0.5. Bu testda tekshirilgan.
- **Bagging:** B ta bootstrap tanlanma (n ta nuqta, **almashtirish bilan**). Har birida ~63.2 % noyob nuqta bo'ladi; qolgan ~36.8 % — **out-of-bag (OOB)** nuqtalar. Forest ehtimoli: `P(y=k|x) = (1/B) Σ_b P_b(y=k|x)`.
- **max_features:** har bo'linishda faqat tasodifiy m ta belgi ko'riladi (odatda m = √d). Bu daraxtlarni bir-biridan farqlantiradi (dekorrelyatsiya).
- **Belgilar muhimligi:** belgi j bo'yicha bo'linishlarda erishilgan (n_tugun bilan tortilgan) gain yig'indisi, jami 1 ga normallangan.

## 4. Bosqichma-bosqich kod

Barcha kod `src/tree.py` da.

**1-qadam: Gini.**
```python
def gini(y, n_classes):
    p = np.bincount(y, minlength=n_classes) / len(y)
    return 1.0 - np.sum(p ** 2)
```

**2-qadam: eng yaxshi bo'linish.** Belgini saralab, kumulyativ sinf sonlari bilan har bir chegarani O(1) da baholaymiz (hammasi O(n log n)).
```python
order = np.argsort(X[:, j]); xs, ys = X[order, j], y[order]
onehot = np.eye(n_classes)[ys]
left_cnt = np.cumsum(onehot, axis=0)[:-1]
right_cnt = onehot.sum(axis=0) - left_cnt
# g_l, g_r — chap/o'ng Gini; weighted = (nl*g_l + nr*g_r)/n
valid = (xs[1:] > xs[:-1]) & (nl >= min_samples_leaf) & (nr >= min_samples_leaf)
```
Chegara — ikki qo'shni **turlicha** qiymat o'rtasi (`valid` shu uchun kerak).

**3-qadam: rekursiv o'stirish.** Tugun sof bo'lsa, chuqurlik chegarasiga yetsa yoki yaxshilovchi bo'linish topilmasa — barg (sinf ulushlari saqlanadi). Aks holda `mask = X[:, j] <= thr` bo'yicha bo'lib, ikkala qismga `_grow` chaqiriladi.

**4-qadam: bashorat.** Ildizdan boshlab `x[feature] <= thr` bo'yicha tushamiz, bargdagi ulushlar — ehtimol.

**5-qadam: random forest.**
```python
idx = rng.integers(0, n, n)          # bootstrap
oob = np.ones(n, bool); oob[idx] = False
tree = DecisionTree(max_features="sqrt").fit(X[idx], y[idx])
```
OOB baho: har nuqta uchun faqat uni **ko'rmagan** daraxtlarning ehtimollarini yig'ib, argmax'ni haqiqiy yorliq bilan solishtiramiz.

## 5. Natijalar va grafiklar

| Tajriba | Noldan | scikit-learn |
|---|---|---|
| Breast cancer, daraxt (depth=4) test | 0.930 | 0.924 |
| Bashoratlar mosligi | 99.4 % | |
| Breast cancer, forest(100) test | 0.930 | 0.936 |
| OOB aniqligi | 0.965 | 0.957 |

**Overfitting egri chizig'i** — train aniqligi chuqurlik bilan 1.0 gacha o'sadi, test esa chuqurlik ≈2 dan keyin tushadi/yassilanadi:

![chuqurlik](figures/chuqurlik_overfitting.png)

**Qaror chegaralari.** Sayoz daraxt qo'pol, cheksiz daraxt "orollar" bilan yodlagan, forest chegarasi silliqroq:

![chegaralar](figures/qaror_chegaralari.png)

*Halol izoh:* bu 120 nuqtali testda forest (0.892) sayoz daraxtdan (0.917) past chiqdi. Farq 3 nuqta atrofida — shovqin darajasida; chuqurlikni test bo'yicha tanlash esa 0.917 ni optimistik qiladi. Aniq xulosa uchun kross-validatsiya kerak.

**OOB va test** daraxtlar soni oshganda taxminan bir-biriga yaqin:

![oob](figures/oob_daraxtlar.png)

**Belgilar muhimligi** — noldan va sklearn rejimlari korrelyatsiyasi 0.935; eng muhim: *worst perimeter, worst concave points, worst area*:

![muhimlik](figures/belgilar_muhimligi.png)

## 6. Ko'p uchraydigan xatolar

1. **Overfitting:** `max_depth`/`min_samples_leaf` ni cheklamaslik. Cheksiz daraxt train'da 100 %.
2. **Ma'lumot sizib chiqishi (data leakage):** chuqurlikni test to'plamida tanlash (biz buni yuqorida ogohlantirdik). Hiperparametrlarni kross-validatsiyada tanlang.
3. **Belgilar muhimligiga ortiqcha ishonish:** impurity-asosli muhimlik ko'p qiymatli (uzluksiz) belgilarga ustunlik beradi va o'zaro bog'liq belgilar orasida bo'linib ketadi. Permutatsion muhimlik ishonchliroq.
4. **Bo'linishda teng qiymatlarni hisobga olmaslik:** bir xil x orasiga chegara qo'yib bo'lmaydi.
5. **OOB ni kam daraxtda ishlatish:** daraxtlar kam bo'lsa, ba'zi nuqtalar hech qachon OOB bo'lmaydi.
6. **Kichik test to'plamiga qarab xulosa chiqarish** — farq shovqinmi, yo'qmi, tekshiring.

## 7. Intervyu savollari

1. **Gini va entropiya farqi?** Ikkalasi ham aralashmani o'lchaydi; amalda natijalar juda yaqin. Gini logarifmsiz — biroz tezroq.
2. **Nega daraxt overfit qiladi?** Cheksiz chuqurlikda har nuqta o'z bargiga tushadi: bias ≈ 0, variance katta.
3. **Random forest variance'ni qanday kamaytiradi?** Bootstrap + tasodifiy belgilar bilan kam korrelyatsiyalangan daraxtlarni o'rtalash: o'rtacha variance ≈ ρσ² + (1−ρ)σ²/B.
4. **OOB baho nima?** Har daraxt ko'rmagan (~36.8 %) nuqtalarda baholash; alohida validatsiyasiz deyarli xolis baho.
5. **Daraxtlarga normallashtirish kerakmi?** Yo'q: bo'linish faqat tartibga bog'liq (monoton o'zgarishlarga invariant).

## 8. Mashqlar

1. **(Oson)** `entropy` mezonini qo'shing (`−Σ p log₂ p`) va Gini bilan aniqlikni solishtiring.
2. **(O'rta)** `min_samples_leaf` ni 1, 5, 10, 20 bilan o'zgartirib, 5-fold kross-validatsiya egri chizig'ini chizing va eng yaxshisini tanlang.
3. **(Qiyin)** Permutatsion muhimlikni (OOB ma'lumotida belgini aralashtirib aniqlik tushishini o'lchash) yozing va impurity muhimligi bilan solishtiring. Regressiya daraxtiga (MSE) o'tkazing.

## 9. Xulosa va manbalar

Daraxt — "agar–unda" qoidalarini ochko'z Gini bo'linishlari bilan o'rganadi; yakka daraxt overfit qiladi, forest bagging orqali variance'ni kamaytiradi, OOB esa bepul baho beradi. Noldan yozilgan versiya scikit-learn bilan 99.4 % bashorat mosligini berdi.

Manbalar: Breiman, *Random Forests* (2001); Hastie, Tibshirani, Friedman, *The Elements of Statistical Learning*, 9 va 15-boblar; scikit-learn hujjatlari (Decision Trees, Ensembles).
