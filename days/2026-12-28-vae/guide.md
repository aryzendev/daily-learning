<div class="cover" markdown="1">

# Variatsion autoenkoder (VAE) noldan

**Sana:** 2026-12-28 · **Daraja:** o'rta–ilg'or · **O'qish vaqti:** ~50 daqiqa

Deep Learning, generativ modellar · PyTorch · sklearn digits

</div>

## 1. Kirish

Ko'pincha bizga faqat *tasvirlar to'plami* beriladi: yorliq yo'q, lekin yangi, shunga o'xshash tasvir yaratish yoki ma'lumotning "yashirin omillarini" topish kerak. Misollar: yangi dori molekulasini taklif qilish, kamera tasvirlaridagi g'alati (anomal) narsani topish, ma'lumotni siqish.

**Autoenkoder (autoencoder, AE)** tasvirni kichik kodga (latent vektor z) siqadi va qaytaradi. Lekin AE'da z fazosi "teshik-teshik": kodlarni biz boshqarmaymiz, tasodifiy z tashlasak ma'nosiz chiqish olamiz. **VAE** latent fazoni *tartibga soladi*, shunda uni N(0,I) dan tanlab yangi tasvir yaratish mumkin.

## 2. Intuitsiya

- AE: har tasvir latent fazoda **bitta nuqta**. Nuqtalar orasidagi bo'shliqda dekoder nima chiqarishini hech kim bilmaydi.
- VAE: har tasvir **bulut** (Gauss) bo'lib kodlanadi — o'rtachasi μ va kengligi σ. Dekoderga bulutdan tasodifiy nuqta beriladi, shuning uchun u qo'shni nuqtalarda ham yaxshi tasvir chiqarishga majbur bo'ladi.
- Yana bir qo'shimcha jazo: barcha bulutlar umumiy "standart bulut" N(0,I) ga yaqin bo'lsin (KL jazosi). Natija: latent fazo uzluksiz, markazga to'plangan, undan tanlash mumkin.
- Ikki kuch muvozanati: rekonstruksiya "har bir tasvirni aniq esla" deydi, KL "hammangiz bir xil bo'ling" deydi.

## 3. Matematika

Belgilar: x — tasvir, z — latent, q(z|x) — enkoder (taxminiy posterior), p(x|z) — dekoder, p(z)=N(0,I) — prior, μ, σ — enkoder chiqishi, ε — standart Gauss shovqin.

![Formulalar](figures/formula.png)

**ELBO (evidence lower bound)** — log p(x) uchun quyi chegara. Ikki had: (1) kutilgan rekonstruksiya log-ehtimoli (biz uni BCE sifatida hisoblaymiz — piksellar [0,1] da, Bernoulli deb qaraymiz); (2) q ning prior'dan uzoqligi (KL). Yo'qotish = −ELBO.

**KL yopiq formulasi** (bitta o'lcham): KL(N(μ,σ²) ‖ N(0,1)) = ½(μ² + σ² − 1 − ln σ²). Kichik misol: μ=1, σ=1 → ½(1+1−1−0)=0.5. μ=0, σ=1 → 0 (q = prior). μ=0, σ=0.5 → ½(0+0.25−1+1.386)=0.318.

**Reparametrizatsiya:** z ni to'g'ridan-to'g'ri N(μ,σ²) dan tanlash gradientni to'sib qo'yadi (tasodifiy tugun orqali hosila yo'q). z = μ + σ·ε yozsak, tasodifiylik ε ga o'tadi (parametrsiz), z esa μ, σ ning silliq funksiyasi: ∂z/∂μ = 1, ∂z/∂σ = ε. Biz σ o'rniga **logvar = ln σ²** chiqaramiz — musbatlik va barqarorlik uchun (σ = exp(logvar/2)).

**β-VAE:** yo'qotish = rekonstruksiya + β·KL. β=1 — haqiqiy ELBO; β→0 AE'ga yaqinlashadi; β katta bo'lsa posterior kollaps.

## 4. Bosqichma-bosqich kod

Ma'lumot: digits piksellari 16 ga bo'linadi (→[0,1]), 75/25 bo'linish.

```python
X, y = load_digits(return_X_y=True)
X = (X / 16.0).astype(np.float32)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
```

**1-qadam — enkoder:** umumiy qatlam, so'ng ikki "bosh": μ va logvar.

```python
self.enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU())
self.mu = nn.Linear(128, d_z)
self.logvar = nn.Linear(128, d_z)
```

**2-qadam — reparametrizatsiya:**

```python
def reparameterize(mu, logvar, eps=None):
    if eps is None:
        eps = torch.randn_like(mu)
    return mu + torch.exp(0.5 * logvar) * eps
```

**3-qadam — dekoder** (logitlar chiqaradi; sigmoid faqat ko'rsatishda):

```python
self.dec = nn.Sequential(nn.Linear(d_z, 128), nn.ReLU(), nn.Linear(128, 64))
```

**4-qadam — KL va −ELBO:**

```python
def kl_gauss(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)

def neg_elbo(logits, x, mu, logvar, beta=1.0):
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(1)
    kl = kl_gauss(mu, logvar)
    return (rec + beta * kl).mean(), rec.mean(), kl.mean()
```
Muhim: rekonstruksiya va KL **namuna bo'yicha yig'indi** (o'lchamlar bo'yicha), keyin batch o'rtachasi — shunda ikki had masshtabi mos.

**5-qadam — o'qitish:** Adam (lr=2e-3), batch 64, 150 epoxa; har qadamda `loss.backward()`.

**6-qadam — yaratish:** `z = torch.randn(n, d_z)`, `torch.sigmoid(dec(z))`.

**7-qadam — tekshiruv:** KL formulasi `torch.distributions.kl_divergence(Normal(mu, σ), Normal(0,1))` bilan 1e-12 aniqlikda mos keladi (testda).

## 5. Natijalar va grafiklar

**O'qitish egri chiziqlari.** −ELBO kamayadi; KL avval qisqa muddat 0.1 gacha tushadi (enkoder prior'ga "yopishadi"), keyin kod ma'lumot olib kira boshlaydi va KL sekin o'sib ~2.5 nats ga yetadi.

![O'qitish](figures/oqitish_egri.png)

**Latent fazo (2D).** AE kodlari tarqoq va masshtabi ixtiyoriy (z1 ∈ [−3, 11]); VAE kodlari N(0,I) atrofida (nuqtali aylana ≈ 2σ) siqilgan, sinflar bir-biriga yaqin va uzluksiz joylashgan.

![Latent](figures/latent_fazo.png)

**Dekoder to'ri.** z ∈ [−2.5, 2.5]² bo'ylab dekoder chiqishi: raqamlar silliq o'zgaradi (9→0→6, 1→7→4) — uzluksizlikning dalili.

![Manifold](figures/manifold.png)

**Prior'dan namunalar.** VAE xilma-xil (9 sinf), lekin xira; AE (N(0,I) dan) aniqroq ko'rinadi, lekin faqat 6 sinf.

![Namunalar](figures/namunalar.png)

**Rekonstruksiya:** test MSE AE 0.0357, VAE 0.0385 (2D da ikkalasi ham yo'qotadi, VAE biroz ko'proq).

![Rekonstruksiya](figures/rekonstruksiya.png)

**β ablyatsiyasi (latent 8).** β=0: rekonstruksiya eng yaxshi (MSE 0.0128) lekin KL=94 — fazo tartibsiz. β=0.1–1: yaxshi muvozanat (9–10 sinf, entropiya 2.28). β=4: **posterior kollaps** — KL≈0.006, namunalar bir xil o'rtacha tasvir.

![Beta](figures/beta_ablyatsiya.png)

Halol eslatma: tashqi sinfligich ishonchi bo'yicha AE(N(0,I)) VAE'dan yuqori (0.78 vs 0.66) chiqdi. Sabab — AE namunalari faqat bir necha aniq sinfga tushdi (xilma-xillik past); shuning uchun ishonch va sinf entropiyasini birga o'qish kerak.

## 6. Ko'p uchraydigan xatolar

1. **KL va rekonstruksiya masshtabi mos emas:** biri `mean` (piksel bo'yicha), boshqasi `sum` — KL ustunlik qiladi → kollaps. Ikkalasini ham namuna bo'yicha yig'ing.
2. **σ ni to'g'ridan-to'g'ri chiqarish:** manfiy yoki 0 bo'lishi mumkin. logvar ishlating.
3. **Posterior kollaps:** β juda katta yoki dekoder juda kuchli. Yechim: KL isitish (annealing: β ni 0 dan 1 gacha oshirish), "free bits".
4. **Test paytida tasodifiy z ishlatish:** rekonstruksiyani baholashda z=μ oling (shovqinsiz).
5. **Sifatni faqat yo'qotish bilan baholash:** past −ELBO yaxshi namunani kafolatlamaydi; xilma-xillik va aniqlikni alohida o'lchang.
6. **Faqat bitta seed:** generativ natijalar seed'ga sezgir; bir necha seed o'rtachasini oling.

## 7. Intervyu savollari

**1. Nima uchun oddiy AE generativ model emas?** Latent fazoda prior yo'q: tasodifiy z ma'nosiz chiqish beradi, kodlar orasi "bo'sh".

**2. Reparametrizatsiya hiylasi nima va nima uchun kerak?** z=μ+σε: tasodifiylikni parametrsiz ε ga o'tkazadi, shunda gradient μ va σ orqali oqadi. Aks holda tanlash amali differensiallanmaydi.

**3. ELBO qanday kelib chiqadi?** log p(x) = ELBO + KL(q(z|x)‖p(z|x)) ≥ ELBO, chunki KL ≥ 0 (Jensen tengsizligi orqali ham olinadi).

**4. β-VAE nima beradi?** β>1 omillarni ajratishga (disentanglement) yordam berishi mumkin, lekin rekonstruksiyani yomonlashtiradi; juda katta β — kollaps.

**5. Posterior kollaps nima?** q(z|x) ≈ p(z) bo'lib qoladi, dekoder z ni e'tiborsiz qoldiradi (KL≈0).

## 8. Mashqlar

1. **(Oson)** `latent_dim=2` da bitta raqamning (masalan, 3) barcha test tasvirlari μ ning o'rtachasi atrofida jamlanishini grafikda ko'rsating.
2. **(O'rta)** KL isitishni (β ni 0 dan 1 gacha 50 epoxada chiziqli oshirish) qo'shing va β=4 dagi kollapsni kamaytira oladimi tekshiring.
3. **(Qiyin)** Anomaliyani aniqlash: VAE ni faqat "0–8" raqamlarda o'qiting, "9" ni anomaliya deb, −ELBO bo'yicha ROC-AUC hisoblang. Yoki: dekoderni Gauss (MSE + o'rganiladigan σ) qiling va natijani Bernoulli bilan solishtiring.

## 9. Xulosa va qo'shimcha manbalar

VAE = autoenkoder + ehtimoliy talqin: enkoder taqsimot chiqaradi, KL latent fazoni N(0,I) ga yaqinlashtiradi, reparametrizatsiya esa buni gradient bilan o'qitish imkonini beradi. Bugun 2D va 8D latent bilan β ning rolini va kollapsni tajribada ko'rdik; asosiy xulosa — rekonstruksiya va tartiblilik o'rtasida savdo bor.

Manbalar: Kingma & Welling, "Auto-Encoding Variational Bayes" (2013), arXiv:1312.6114; Higgins va boshq., "β-VAE" (ICLR 2017); Doersch, "Tutorial on Variational Autoencoders", arXiv:1606.05908.
