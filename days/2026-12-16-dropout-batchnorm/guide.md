<div class="cover" markdown="1">

# Dropout va Batch Normalization

### NumPy'da noldan — PyTorch bilan solishtirilgan

**Sana:** 2026-12-16 · **Daraja:** o'rta · **O'qish vaqti:** ~35 daqiqa

Deep Learning yo'nalishi, 3-dars. Oldingi darslar: MLP va backpropagation, optimizatorlar.

</div>

## 1. Kirish

Tasavvur qiling: 300 ta qo'lda yozilgan raqam rasmi bilan neyron tarmoq o'qitmoqchimiz. Tarmoq katta (64-256-256-10), ma'lumot esa kam. Natija: train'dagi yo'qotish (loss) deyarli 0, ammo test'da xatolar bor — bu **overfitting** (haddan tashqari moslashish): tarmoq umumiy qonuniyatni emas, mashq namunalarini yodlab oladi. Ikkinchi muammo — chuqur tarmoqda qatlamdan qatlamga o'tganda aktivatsiyalar masshtabi o'zgarib ketadi va katta o'qish tezligi (learning rate) bilan o'qitish buziladi.

Bugun ikkita klassik yechimni noldan yozamiz:
- **Dropout** — overfitting'ga qarshi regulyarizatsiya (regularization).
- **Batch normalization (BN)** — o'qitishni barqarorlashtiradi va katta LR'ga imkon beradi.

## 2. Intuitsiya

**Dropout.** Jamoada har kuni tasodifiy ishchilarning bir qismi kelmaydi. Shunda hech kim "boshqalar baribir hal qiladi" deb bir-biriga tayanib qolmaydi, har kim mustaqil foydali bo'lishga majbur. Tarmoqda ham har qadamda neyronlarning bir qismi tasodifiy o'chiriladi, shuning uchun neyronlar bir-biriga haddan tashqari "moslashib" ketolmaydi. Test vaqtida hamma neyron ishlaydi — bu ko'p xil kichik tarmoqlar ansamblining o'rtachasiga o'xshaydi.

**Batch normalization.** Har bir qatlam kirishini "standart shkalaga" keltirib beramiz: o'rtacha 0, dispersiya 1. Oldingi qatlam parametrlari o'zgarsa ham, keyingi qatlam doim tanish shkaladagi ma'lumot ko'radi. Lekin butunlay qat'iy qilib qo'ymaymiz: o'rgatiladigan γ (masshtab) va β (siljish) tarmoqqa kerak bo'lsa normallashtirishni "bekor qilish" imkonini beradi.

## 3. Matematika

**Dropout (teskari/inverted variant).** Har bir neyron uchun mustaqil m ~ Bernoulli(1−p):

```
o'qitishda:  y = x · m / (1 − p)        (m ∈ {0,1}, P(m=1) = 1−p)
testda:      y = x
```
`1/(1−p)` ga ko'paytirish sababi: E[y] = x·(1−p)/(1−p) = x, ya'ni kutilma saqlanadi va test vaqtida qo'shimcha masshtablash kerak emas. Backward: `dx = dy · m / (1 − p)` (o'chirilgan neyronlarga gradient o'tmaydi).

**Batch normalization.** Batch hajmi N, har bir xususiyat (feature) uchun alohida:

```
μ  = (1/N) Σ xᵢ                       batch o'rtachasi
σ² = (1/N) Σ (xᵢ − μ)²                batch dispersiyasi
x̂ᵢ = (xᵢ − μ) / √(σ² + ε)             normallashtirish  (ε = 1e-5 — nolga bo'linishdan saqlaydi)
yᵢ = γ · x̂ᵢ + β                       o'rgatiladigan masshtab va siljish
```
Testda batch statistikasi o'rniga o'qitish davomida yig'ilgan yugurma (running) qiymatlar ishlatiladi:
`running ← (1 − m)·running + m·batch_stat`, m = 0.1.

**Backward.** γ va β gradientlari: `dγ = Σ dyᵢ·x̂ᵢ`, `dβ = Σ dyᵢ`. x bo'yicha gradient murakkabroq, chunki μ va σ² ning o'zi ham x ga bog'liq — zanjir qoidasi uchta yo'ldan keladi. Natija (dx̂ = dy·γ):

```
dx = (1/N) · (1/√(σ²+ε)) · ( N·dx̂ − Σ dx̂ − x̂ · Σ(dx̂·x̂) )
```
Ma'nosi: dx̂ dan uning o'rtachasini va x̂ bilan korrelyatsiyali qismini ayiramiz — normallashtirish bu yo'nalishlarda gradientni "yutadi".

**Kichik hisob.** Bitta xususiyat, batch = [1, 2, 3]: μ = 2, σ² = 2/3 ≈ 0.667, √σ² ≈ 0.816. x̂ = [−1.22, 0, 1.22]. Yig'indisi 0, dispersiyasi 1 — kutilganidek.

## 4. Bosqichma-bosqich kod

Hammasi `src/layers.py` da. Har bir qatlamda `forward(x, train)` va `backward(dout)`.

**1-qadam: Dropout.**
```python
class Dropout:
    def forward(self, x, train=True):
        if not train or self.p == 0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.p) / (1 - self.p)
        return x * self.mask
    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask
```
Maska ham 0/1 ni, ham `1/(1−p)` masshtabni o'z ichiga oladi; backward'da xuddi shu maska ishlatiladi.

**2-qadam: BN forward.**
```python
mu, var = x.mean(0), x.var(0)
self.running_mean = (1 - m) * self.running_mean + m * mu
self.running_var  = (1 - m) * self.running_var  + m * var * n / (n - 1)
self.inv_std = 1.0 / np.sqrt(var + self.eps)
self.xhat = (x - mu) * self.inv_std
return self.gamma * self.xhat + self.beta
```
Diqqat: normallashtirishda dispersiya 1/N bilan, yugurma dispersiyada esa PyTorch yo'nalishsiz (n/(n−1)) bahoni saqlaydi — shu tafsilot tufayli testda eval natijalari to'liq mos keldi.

**3-qadam: BN backward.**
```python
self.grads[0][...] = (dout * self.xhat).sum(0)   # dgamma
self.grads[1][...] = dout.sum(0)                 # dbeta
dxhat = dout * self.gamma
return self.inv_std / n * (n * dxhat - dxhat.sum(0) - self.xhat * (dxhat * self.xhat).sum(0))
```

**4-qadam: tarmoqni yig'ish.** Blok: `Linear → BN → ReLU → Dropout`. `build_mlp(sizes, p_drop, bn)` shuni qiladi.

**5-qadam: o'qitish.** `train()` mini-batch (32) bilan o'qitadi, har epoxada **eval rejimida** (`train=False`) train/test baholaydi — muhim: baholashda dropout o'chiq, BN yugurma statistikadan foydalanadi.

**6-qadam: tekshirish.** `tests/` da BN `torch.nn.BatchNorm1d` bilan (train/eval/backward), butun tarmoq sonli gradient bilan solishtirilgan.

## 5. Natijalar va grafiklar

300 ta train namunasi, Adam 1e-3, 100 epoxa, 3 seed:

| Sozlama | Test aniqligi | Test loss |
|---|---|---|
| Oddiy | 0.9475 ± 0.0089 | 0.186 |
| Dropout 0.3 | 0.9528 ± 0.0089 | 0.187 |
| BatchNorm | 0.9528 ± 0.0054 | 0.158 |
| BN + Dropout 0.3 | 0.9572 ± 0.0088 | 0.147 |

![O'qitish egri chiziqlari](figures/oqitish_egri.png)

**Talqin.** Punktir (train loss) hammasida deyarli 0 ga tushadi — tarmoq train'ni to'liq yodlaydi. Test loss esa ~0.15–0.19 da to'xtaydi: bu "umumlashtirish bo'shlig'i" (generalization gap). BN va BN+dropout bo'shliqni biroz kamaytiradi. Lekin aniqlik farqlari (≈0.5 foiz punkt) seed'lar orasidagi tarqoqlikka (≈0.9) yaqin — bu yerda "BN+dropout eng yaxshi" deb qat'iy xulosa qilib bo'lmaydi, faqat yo'nalish mos keladi.

![Learning rate sezgirligi](figures/lr_sezgirlik.png)

**Talqin.** Bu eng ishonchli natija: SGD+momentum lr=0.3 da oddiy tarmoq butunlay buziladi (aniqlik 0.10 ≈ tasodifiy taxmin), BN li tarmoq esa 0.969 beradi. BN ~10 baravar katta LR'ni ko'taradi. Lekin lr=1.0 da BN ham yordam bera olmaydi.

![Dropout p tanlovi](figures/dropout_p.png)

**Talqin.** p=0.1–0.5 oralig'ida kichik yaxshilanish; p=0.9 da tarmoq underfitting'ga tushadi (0.38) — dropout haddan tashqari kuchli. Ya'ni p — sozlanadigan giperparametr.

## 6. Ko'p uchraydigan xatolar

1. **`eval()` ni unutish.** Test vaqtida dropout o'chiq bo'lishi va BN yugurma statistikadan foydalanishi kerak. Aks holda natijalar tasodifiy va noto'g'ri bo'ladi.
2. **Juda kichik batch bilan BN.** N=1–2 da batch statistikasi shovqinli (N=1 da dispersiya 0). Bunday holda LayerNorm/GroupNorm ishlating.
3. **Dropout masshtablashni unutish.** `1/(1−p)` siz o'qitish va test aktivatsiyalari masshtabi mos kelmaydi.
4. **Statistikani butun ma'lumotdan hisoblash (data leakage).** Standartlashtirish mu/std ni faqat train'dan oling. Bugun yana bir tuzoq: kichik train'da std≈0 bo'lgan xususiyatlar test'da portlaydi — std'ga pastki chegara qo'ying. Biz birinchi urinishda test loss ≈ 1e5 olganmiz.
5. **Juda katta p.** p=0.9 da tarmoq o'rganolmaydi (underfitting).
6. **BN oldidan bias.** BN o'zi β bilan siljitadi, shuning uchun undan oldingi `Linear` dagi bias ortiqcha (zararsiz, lekin befoyda).

## 7. Intervyu savollari

**1. Nima uchun dropout'da `1/(1−p)` ga ko'paytiriladi?** Chiqishning matematik kutilmasi o'zgarmasligi uchun; shunda test vaqtida alohida masshtablash kerak emas.

**2. BN o'qitish va testda qanday farq qiladi?** O'qitishda joriy batch statistikasi, testda o'qitish davomida yig'ilgan yugurma o'rtacha/dispersiya ishlatiladi, shuning uchun test natijasi batchdagi boshqa namunalarga bog'liq emas.

**3. BN nima uchun katta LR'ga imkon beradi?** Aktivatsiyalar masshtabini barqarorlashtiradi, shuning uchun parametr o'zgarishi keyingi qatlamlarda portlash yoki yo'qolishga olib kelmaydi; yo'qotish sirti silliqroq bo'ladi (ichki kovariat siljish tushuntirishi bahsli, silliqlik tushuntirishi hozir ko'proq qabul qilingan).

**4. BN va dropout'ni birga ishlatish mumkinmi?** Ha, lekin ehtiyot bilan: dropout dispersiyani train va test'da boshqacha qiladi ("variance shift"), BN esa yugurma dispersiyani train'dagi dropout bilan yig'adi. Amalda ko'pincha BN'dan keyin dropout qo'yiladi yoki dropout kamaytiriladi.

**5. Transformer'larda nega BN emas, LayerNorm?** Ketma-ketliklar uzunligi va batch hajmi o'zgaruvchan bo'lgani uchun batch statistikasi barqaror emas; LayerNorm har bir namuna ichida normallashtiradi.

## 8. Mashqlar

1. **(Oson)** `run.py` da dropout p=0.3 ni 0.5 ga o'zgartirib, 4 ta sozlama jadvalini qayta chiqaring. Qaysi natija o'zgardi, qaysi biri seed shovqini ichida qoldi?
2. **(O'rta)** `BatchNorm1d` ga `momentum` ning 0.01, 0.1, 0.5 qiymatlarini sinab, eval aniqligi qanday o'zgarishini o'lchang. Nima uchun juda katta momentum yomon?
3. **(Qiyin)** `LayerNorm` ni noldan yozing (statistika batch bo'yicha emas, xususiyatlar bo'yicha), backward formulasini chiqaring, `torch.nn.LayerNorm` bilan va sonli gradient bilan tekshiring. Keyin batch=2 bilan BN va LayerNorm'ni solishtiring.

## 9. Xulosa va qo'shimcha manbalar

- Dropout — neyronlarni tasodifiy o'chirib, overfitting'ni kamaytiradi; BN — aktivatsiyalarni normallashtirib, o'qitishni barqarorlashtiradi va katta LR'ga yo'l ochadi.
- Ikkalasi ham train va eval rejimida boshqacha ishlaydi — doim `train=False` bilan baholang.
- Bu kichik tajribada eng aniq tasdiqlangan effekt: BN bilan LR sezgirligi. Aniqlikdagi farqlar esa shovqin darajasiga yaqin.

Manbalar:
- Srivastava va boshq., *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*, JMLR 2014.
- Ioffe, Szegedy, *Batch Normalization*, ICML 2015 (arXiv:1502.03167).
- Santurkar va boshq., *How Does Batch Normalization Help Optimization?*, NeurIPS 2018 (arXiv:1805.11604).
- PyTorch hujjatlari: `torch.nn.BatchNorm1d`, `torch.nn.Dropout`.
