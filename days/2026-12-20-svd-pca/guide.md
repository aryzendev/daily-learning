<div class="cover" markdown="1">

# SVD va PCA

**Matritsani "o'qlar bo'yicha" tushunish: chiziqli algebra asosi**

Sana: 2026-12-20 · Daraja: o'rta · O'qish vaqti: ~50 daqiqa

Yo'nalish 3: matematik asos

</div>

## 1. Kirish

Raqamlar rasmi 8×8 = 64 pikseldan iborat. 64 ta son bilan ishlash qimmat, ularning ko'pi esa bir-biriga bog'liq (qo'shni piksellar o'xshash). Savol: ma'lumotni kamroq sondan iborat ko'rinishga **deyarli yo'qotishsiz** siqish mumkinmi? Real hayotda bu rasm siqish, shovqinni tozalash, tavsiya tizimlari (foydalanuvchi × film matritsasi) va tezroq o'qitish uchun kerak. Javob — singulyar qiymatlar bo'yicha yoyilish (SVD, Singular Value Decomposition).

## 2. Intuitsiya

Ma'lumot nuqtalari bulutini tasavvur qiling. Bulut hamma yo'nalishda bir xil emas: bir yo'nalishda uzun, boshqasida tor (tuxum shakli). SVD shu "asosiy o'qlar"ni topadi: birinchi o'q — bulut eng cho'zilgan yo'nalish, ikkinchisi unga tik va keyingi eng cho'zilgan, va hokazo. Har o'qdagi cho'zilish miqdori — singulyar qiymat. Kichik singulyar qiymatli o'qlarni tashlab yuborsak, ma'lumotning ko'p qismi saqlanib qoladi. PCA (Principal Component Analysis, bosh komponentalar tahlili) aynan shu: avval ma'lumotni markazlashtiramiz, so'ng SVD qilamiz.

## 3. Matematika

Belgilar: `A` — n×d matritsa (n namuna, d belgi), `U` (n×r) va `V` (d×r) — ortonormal ustunli matritsalar, `σ₁ ≥ σ₂ ≥ … ≥ σ_r > 0` — singulyar qiymatlar, r — rank.

- **SVD:** `A = U · diag(σ) · Vᵀ`. Ustunlar `V` — kirish fazosidagi asosiy yo'nalishlar, `U` — chiqish tomondagi.
- **Xos vektorlar bilan aloqa:** `AᵀA = V · diag(σ²) · Vᵀ`. Demak V — AᵀA ning xos vektorlari, σ — xos qiymatlarning ildizi, `U = A V / σ`.
- **Eckart–Young:** eng yaxshi rank-k yaqinlashuv `A_k = Σ_{i≤k} σᵢ uᵢ vᵢᵀ`, xatosi `‖A − A_k‖_F = sqrt(σ²_{k+1} + … + σ²_r)`.
- **PCA:** `Xc = X − mean`. Dispersiya `σᵢ² / (n−1)`; tushuntirilgan dispersiya ulushi `σᵢ² / Σσ²`. Proyeksiya `Z = Xc · V[:, :k]`; tiklash `X̂ = Z · V_kᵀ + mean`.
- **Pseudo-teskari:** `A⁺ = V diag(1/σ) Uᵀ`, eng kichik kvadratlar yechimi `w = A⁺ y`.

Kichik misol: `A = [[3,0],[0,2]]` bo'lsa, U = V = birlik matritsa, σ = (3, 2). Rank-1 yaqinlashuv: `[[3,0],[0,0]]`, xato = 2 = σ₂ (formulaga mos).

## 4. Bosqichma-bosqich kod

**1-qadam. AᵀA ning xos vektorlari orqali SVD** (`src/svd_pca.py`):
```python
evals, V = np.linalg.eigh(A.T @ A)            # o'sish tartibida
order = np.argsort(evals)[::-1]               # kamayish tartibiga o'tkazamiz
S = np.sqrt(np.clip(evals[order], 0, None))   # σ = sqrt(xos qiymat)
r = int(np.sum(S > 1e-8 * S[0]))              # rank
U = A @ V[:, :r] / S[:r]                      # U = A V / σ
```

**2-qadam. Quvvat usuli:** tasodifiy `v` ni qayta-qayta `AᵀA` ga ko'paytirib normallaymiz — u eng katta xos vektorga yaqinlashadi. So'ng topilgan komponentni `R -= σ u vᵀ` bilan ayiramiz (deflyatsiya) va keyingisini topamiz.
```python
for _ in range(n_iter):
    v = R.T @ (R @ v); v /= np.linalg.norm(v)
s = np.linalg.norm(R @ v); u = R @ v / s
R = R - s * np.outer(u, v)
```

**3-qadam. Past rangli yaqinlashuv:** `(U[:, :k] * S[:k]) @ Vt[:k]`.

**4-qadam. PCA:** `Xc = X - X.mean(0)`; `U, S, Vt = np.linalg.svd(Xc, full_matrices=False)`; komponentlar = `Vt[:k]`; dispersiya = `S**2/(n-1)`; `transform = Xc @ Vt[:k].T`.

## 5. Natijalar va grafiklar

SVD qayta tiklash xatosi 2.9e-11, singulyar qiymatlar numpy bilan 1.8e-11 gacha mos. PCA dispersiya nisbati [0.1489, 0.1362] — sklearn bilan bir xil.

![scree](figures/scree.png)

Chapda: dispersiya birinchi komponentlarda to'plangan. O'ngda: 95% dispersiya uchun 29 ta komponent yetadi (64 dan).

![low rank](figures/low_rank.png)

Rank 1 da raqam tanib bo'lmaydi, rank 10–20 da aniq ko'rinadi, to'liq rankda asl rasm.

![eckart](figures/eckart_young.png)

Haqiqiy xato va nazariy `sqrt(Σ qolgan σ²)` chiziqlari ustma-ust tushadi — teorema tajribada tasdiqlandi.

![pca2d](figures/pca_2d.png)

2 ta komponent bilan ham sinflar qisman ajraladi, lekin ko'p ustma-ust tushadi (aniqlik atigi 0.585).

![acc](figures/pca_accuracy.png)

Aniqlik komponentlar soni bilan oshadi: k=10 da 0.939, k=30 da 0.959, asl 64 o'lchamda 0.961. Ya'ni o'lchamni ikki baravar kamaytirib, deyarli hech narsa yo'qotmadik.

## 6. Ko'p uchraydigan xatolar

- **Markazlashtirmaslik.** PCA'dan oldin o'rtachani ayirmasangiz, birinchi komponent shunchaki "o'rtacha yo'nalish" bo'lib qoladi.
- **Ma'lumot sizib chiqishi (data leakage).** PCA'ni train+test ustida fit qilmang: faqat train'da fit qiling, test'ni shu o'zgartirish bilan transform qiling (biz shunday qildik).
- **Masshtabni e'tiborsiz qoldirish.** Belgilar turli birlikda bo'lsa, katta masshtabli belgi PCA'da hukmronlik qiladi — avval standartlashtiring (bu ma'lumotda piksellar bir xil shkalada).
- **Raqamli aniqlik.** AᵀA orqali SVD shartlanganlikni kvadratga oshiradi: kichik σ lar noto'g'ri chiqadi (biz buni 62-singulyar qiymatda ko'rdik: 2e-6, aslida ~1e-14). Amalda `np.linalg.svd` ishlating.
- **Belgi noaniqligi.** `v` va `−v` ikkalasi ham to'g'ri; komponentlarni taqqoslaganda abs oling.

## 7. Intervyu savollari

1. **PCA va SVD o'rtasidagi bog'liqlik nima?** PCA — markazlashtirilgan ma'lumotning SVD'si: komponentlar = V ustunlari, dispersiya = σ²/(n−1).
2. **Eckart–Young nimani aytadi?** Frobenius (va spektral) normada eng yaxshi rank-k yaqinlashuv — dastlabki k ta singulyar uchlik; xato = qolgan σ² yig'indisining ildizi.
3. **Nechta komponent tanlash kerak?** Yig'indi dispersiya (masalan, 95%), scree grafigidagi "tirsak" yoki kross-validatsiya bilan (oxirgi model aniqligi bo'yicha).
4. **PCA qachon yomon ishlaydi?** Chiziqli bo'lmagan tuzilmada, masshtablar turlicha bo'lganda, va yo'nalish dispersiyasi sinf ajratishga aloqasi bo'lmaganda (PCA nazoratsiz).
5. **Nega SVD'ni AᵀA orqali hisoblamaymiz?** Shartlanganlik kvadratga ko'tariladi, kichik singulyar qiymatlar aniqligini yo'qotadi.

## 8. Mashqlar

1. **(Oson)** `k` ni 1 dan 64 gacha o'zgartirib, rank-k yaqinlashuv xatosining grafigini chizing va xatoning dastlabki 50% kamayishi uchun kerakli k ni toping.
2. **(O'rta)** `StandardScaler` bilan standartlangan ma'lumotda PCA qiling va dispersiya nisbatlarini standartlanmagan holat bilan solishtiring. Nega farq qiladi?
3. **(Qiyin)** Quvvat usulini bir vaqtda k ta vektor uchun (subspace/orthogonal iteration, har qadamda QR) yozing va tezligini deflyatsiya versiyasi bilan solishtiring.

## 9. Xulosa va qo'shimcha manbalar

SVD har qanday matritsani "o'qlar × cho'zilish × o'qlar" ko'rinishida yozadi; PCA — uning ma'lumotga qo'llanishi; Eckart–Young esa siqishning eng yaxshi ekanini kafolatlaydi. Kod: `src/svd_pca.py`, testlar: `tests/`.

Manbalar: Gilbert Strang, *Linear Algebra and Its Applications* (SVD bobi); MIT 18.06 ochiq kursi; scikit-learn hujjatlari: `sklearn.decomposition.PCA`.
