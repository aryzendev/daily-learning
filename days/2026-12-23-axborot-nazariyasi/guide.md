<div class="cover">

# Axborot nazariyasi: entropiya, kross-entropiya va KL

**ML uchun matematik asos**

Sana: 2026-12-23 · Daraja: boshlang'ich–o'rta · O'qish vaqti: ≈ 40 daqiqa

</div>

## 1. Kirish

Siz rasmni "mushuk/it" deb tasniflaydigan model o'qityapsiz. Modelning chiqishi — ehtimollar taqsimoti, masalan (0.7, 0.3). Haqiqat esa (1, 0). Ikki taqsimot qanchalik "farq qiladi"ni qanday o'lchaymiz? Javob — axborot nazariyasi: kross-entropiya (cross-entropy) loss aynan shu masofani o'lchaydi. Shu bilan birga qaror daraxti ham "qaysi savol ko'proq noaniqlikni yo'qotadi" deb axborot yutug'idan (information gain) foydalanadi.

Real misol: ob-havo. Sahroda "ertaga yomg'ir yog'adimi?" savolining javobi deyarli doim "yo'q" — xabar yangi narsa aytmaydi. Londonda esa 50/50 — javob ko'proq axborot beradi. Entropiya shu "yangilik"ni sonda ifodalaydi.

## 2. Intuitsiya

- **Ajablanish (surprise):** kam ehtimolli voqea ko'proq ajablantiradi. 1/1000 ehtimolli voqea sodir bo'lsa — katta axborot.
- **Entropiya (entropy):** o'rtacha ajablanish. Taqsimot qanchalik "tekis" bo'lsa, shunchalik noaniq, entropiya shunchalik katta.
- **Kross-entropiya:** haqiqat p bo'lsa-yu, biz q deb o'ylab "ajablansak", o'rtacha ajablanish.
- **KL-divergensiya (KL divergence):** q ni ishlatganimiz uchun to'laydigan "ortiqcha narx": kross-entropiya minus entropiya. Hech qachon manfiy emas.
- **O'zaro axborot (mutual information):** Y ni bilish X haqidagi noaniqlikni qanchaga kamaytiradi.

## 3. Matematika

Barcha yig'indilar natijalar bo'yicha, log — natural (birlik: nat); log₂ bo'lsa birlik — bit.

```
Ajablanish:        s(x)   = -log p(x)
Entropiya:         H(p)   = -Σ p(x) log p(x)
Kross-entropiya:   H(p,q) = -Σ p(x) log q(x)
KL-divergensiya:   KL(p‖q) = Σ p(x) log( p(x)/q(x) ) = H(p,q) - H(p)
O'zaro axborot:    I(X;Y) = KL( P(x,y) ‖ P(x)P(y) ) = H(X) + H(Y) - H(X,Y)
Axborot yutug'i:   IG = H(y) - Σ_j (n_j/n) H(y_j)    (j — bo'linishdan keyingi bolalar)
```

Belgilar: p — haqiqiy taqsimot, q — model taqsimoti, x — natija (sinf), 0·log 0 = 0 deb olinadi.

**Kichik hisob.** p = (0.3, 0.7). H = −0.3 ln 0.3 − 0.7 ln 0.7 = 0.361 + 0.250 = 0.611 nat = 0.881 bit. Agar q = (0.5, 0.5) deb o'ylasak: H(p,q) = ln 2 = 0.693, demak KL = 0.693 − 0.611 = 0.082 nat — "noto'g'ri taxmin narxi".

**Muhim bog'lanish.** p (ma'lumot) belgilangan, q = model bo'lsa, H(p) o'zgarmaydi. Shuning uchun CE ni kamaytirish = KL ni kamaytirish = ehtimoli (likelihood) maksimallashtirish (MLE, 12-17 kun).

**Barqaror softmax.** CE = −z_y + log Σ exp(z_k). Logsumexp: log Σ exp(z_k) = m + log Σ exp(z_k − m), m = max z. Bu exp'ning to'lib ketishini (overflow) oldini oladi.

## 4. Bosqichma-bosqich kod

Hammasi `src/info.py` da.

**1-qadam — entropiya.** 0·log 0 muammosi uchun p>0 maskasi:
```python
def entropiya(p, base=None):
    p = np.asarray(p, float)
    m = p > 0
    return float(-(p[m] * _log(p[m], base)).sum())
```

**2-qadam — kross-entropiya va KL.** KL = Σ p log(p/q); agar p>0 joyda q=0 bo'lsa — cheksiz (model "mumkin emas" degan voqea yuz berdi):
```python
def kl(p, q, base=None):
    m = p > 0
    if np.any(q[m] <= 0): return float("inf")
    return float((p[m] * _log(p[m] / q[m], base)).sum())
```

**3-qadam — o'zaro axborot.** Chastotalardan qo'shma jadval, so'ng KL(qo'shma ‖ ko'paytma):
```python
J = np.zeros((len(xs), len(ys))); np.add.at(J, (xi, yi), 1)
px, py = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
I = kl(J.ravel()/J.sum(), (px @ py).ravel()/J.sum()**2)
```
(kodda normallashtirish `qoshma_dan_ozaro_axborot` ichida.)

**4-qadam — barqaror log-softmax:**
```python
def logsumexp(z, axis=-1):
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)
def log_softmax(z): return z - logsumexp(z, -1)[..., None]
```

**5-qadam — axborot yutug'i:** bo'linishdan oldingi entropiyadan, og'irliklangan bolalar entropiyasini ayiramiz; `eng_yaxshi_bolinish` barcha belgi va chegaralarni sinab eng kattasini oladi.

## 5. Natijalar va grafiklar

![Entropiya va kross-entropiya](figures/entropiya_kross.png)

Chapda: Bernulli entropiyasi p=0.5 da maksimal (1 bit), ikki chetda 0; Gini deyarli shu shaklda — shuning uchun daraxtlarda ikkalasi o'xshash natija beradi. O'ngda: p=0.3 belgilanganda H(p,q) q=p da minimal va aynan H(p) ga teng (0.881 bit).

![To'g'ri va teskari KL](figures/kl_tomonlari.png)

Ikki cho'qqili p ni bitta Gauss bilan yaqinlashtirsak: KL(p‖q) ikkala cho'qqini qoplaydi (m=0, σ=3.1, oraliq bo'sh joy ham ehtimol oladi), KL(q‖p) esa bitta cho'qqini tanlaydi (m=−3, σ=0.8). Shuning uchun KL nosimmetrik: VAE'da teskari KL, MLE'da to'g'ri KL ishlatiladi.

![Softmax barqarorligi](figures/softmax_barqarorlik.png)

Oddiy softmax logit masshtabi 100 dan keyin buziladi (nan/inf), log-softmax esa 1500 gacha ham chekli.

![Piksellarning o'zaro axboroti](figures/ozaro_axborot_digits.png)

digits'da piksel–raqam o'zaro axboroti 0 dan 0.32 nat gacha; chetdagi piksellar (doim 0) hech narsa aytmaydi, markazga yaqin piksellar eng informativ. Yorliq entropiyasi 2.302 ≈ ln 10.

![CE kamayishi](figures/ce_kamayishi.png)

Logistik model kross-entropiyasi ln 2 = 0.693 (tasodifiy taxmin) dan 0.207 gacha tushdi. Yorliqlar qat'iy (H=0) bo'lgani uchun CE = KL.

Tasdiqlash: entropiya/KL scipy bilan 1e-12, softmax CE `log_loss` bilan 1e-10, o'zaro axborot `mutual_info_score` bilan 1e-12 gacha mos; iris ildiz bo'linishi sklearn bilan bir xil yutuq (0.6365 nat).

## 6. Ko'p uchraydigan xatolar

1. **Barqarorlikni unutish:** `np.log(softmax(z))` o'rniga `log_softmax` ishlating — aks holda nan.
2. **Birliklar:** sklearn entropiyani bitda, ko'p kutubxonalar natda hisoblaydi. Solishtirishda birlikni tekshiring.
3. **KL ni masofa deb o'ylash:** u nosimmetrik va uchburchak tengsizligini bajarmaydi. Simmetrik kerak bo'lsa — Jensen–Shannon.
4. **q=0 muammosi:** p>0, q=0 bo'lsa KL = ∞. Amalda epsilon yoki smoothing qo'shiladi.
5. **Argumentlar tartibi:** KL(p‖q) ≠ KL(q‖p); PyTorch'da `kl_div` kirish tartibi kutilmagan (log-ehtimol birinchi).
6. **O'zaro axborotda diskretlash:** uzluksiz belgini qanday guruhlash natijaga ta'sir qiladi; kichik tanlanmada MI ni yuqori baholaydi (overfitting).

## 7. Intervyu savollari

**1. Nega klassifikatsiyada MSE emas, kross-entropiya?** CE ehtimoliy modeldan (Bernulli/kategorial MLE) chiqadi va noto'g'ri, lekin ishonchli bashoratni qattiq jazolaydi; softmax bilan gradienti (p − y) oddiy va to'yinmaydi, MSE esa sigmoidda to'yinadi.

**2. KL va kross-entropiya o'rtasidagi bog'liqlik?** H(p,q) = H(p) + KL(p‖q). H(p) modelga bog'liq emas, shuning uchun ikkalasini minimallashtirish bir xil.

**3. Nega KL nosimmetrik va bu nimaga olib keladi?** To'g'ri KL (mode-covering) q ni p ning hamma joyini qoplashga majbur qiladi, teskari KL (mode-seeking) bitta cho'qqiga yopishtiradi.

**4. Daraxtda entropiya va Gini farqi?** Ikkalasi o'xshash shaklda, amalda ko'pincha bir xil daraxt; Gini log hisoblamagani uchun tezroq.

**5. Log-sum-exp hiylasi nima?** Maksimumni ayirib, exp'ni [0,1] da ushlab, overflow'ni oldini olish; natija matematik jihatdan aynan teng.

## 8. Mashqlar

**Oson.** p = (0.5, 0.25, 0.25) uchun H ni bitda qo'lda hisoblang (javob 1.5 bit) va `entropiya(p, 2)` bilan tekshiring.

**O'rta.** `js` funksiyasidan foydalanib, p = (0.9, 0.1) va q = (0.5, 0.5) uchun KL(p‖q), KL(q‖p), JS ni hisoblang; JS simmetrik va ≤ ln 2 ekanini tekshiring.

**Qiyin.** Entropiya o'rniga Gini ishlatadigan `eng_yaxshi_bolinish` variantini yozing va breast_cancer ma'lumotida ildiz bo'linish belgisi/chegarasi entropiya bilan bir xilmi, solishtiring. Keyin teng yutuqli bo'linishlar bo'lsa nima bo'lishini tushuntiring.

## 9. Xulosa va qo'shimcha manbalar

Bir tushuncha — "ajablanish" — orqali ML ning to'rt ko'rinishini bog'ladik: CE yo'qotishi, MLE, daraxt mezoni va feature selection. Eslab qoling: **CE = H + KL**; **KL nosimmetrik**; **log-softmax ishlating**.

Manbalar: C. Shannon, "A Mathematical Theory of Communication" (1948); Cover & Thomas, *Elements of Information Theory*; C. Bishop, *Pattern Recognition and Machine Learning*, 1.6-bo'lim; scikit-learn hujjatlari (`mutual_info_score`, `log_loss`).
