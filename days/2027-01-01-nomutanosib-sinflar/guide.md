<div class="cover" markdown="1">

# Nomutanosib sinflar: firibgarlikni aniqlash

**End-to-end loyiha qo'llanmasi**

Sana: 2027-01-01 · Daraja: o'rta · O'qish vaqti: ~45 daqiqa

</div>

## 1. Kirish

Bank har kuni minglab karta tranzaksiyalarini ko'radi. Ularning atigi ~1% firibgarlik. Model qurish oson ko'rinadi, lekin bu yerda klassik tuzoqlar bor: "hammasi normal" deb javob beradigan model 99% aniqlikka ega bo'ladi, lekin bitta firibgarni ham tutmaydi. Bu qo'llanmada:

- nomutanosib sinflar (imbalanced classes) uchun to'g'ri metrikalarni tanlaymiz;
- class_weight, tasodifiy oversampling va SMOTE'ni solishtiramiz;
- xarajatga qarab chegarani (threshold) tanlaymiz;
- ehtimollar kalibratsiyasi va ma'lumot sizib chiqishi (data leakage) xavfini ko'ramiz.

Barcha kod: `src/imbalance.py` (NumPy, noldan), tajriba: `src/run.py`.

## 2. Intuitsiya

Tasavvur qiling, 1000 ta qopdan bittasida oltin bor. "Hammasida oltin yo'q" desangiz 99.9% to'g'ri bo'lasiz — lekin foydasiz. Muhimi — oltinli qopni **topish** va har bir xato turining **narxini** bilish: oltinni o'tkazib yuborish (FN) qimmat, bo'sh qopni ochish (FP) arzon.

Uch g'oya:
1. Model avval **saralaydi** (skor beradi), keyin biz **chegara** qo'yamiz. Saralash sifati (AUC/AP) va chegara — ikki alohida masala.
2. Ozchilik sinfini "ko'paytirish" (oversampling) modelga ozchilikka ko'proq e'tibor berishni o'rgatadi, lekin yangi axborot qo'shmaydi.
3. Chegarani 0.5 da qoldirish odatda xato; uni xarajatga qarab validatsiyada tanlang.

## 3. Matematika

![formulalar](figures/formulalar.png)

- **TP, FP, FN** — to'g'ri musbat, yolg'on musbat, o'tkazib yuborilgan musbat. Precision — signallarimizning qancha qismi haqiqiy; recall — firibgarlarning qancha qismini tutdik.
- **AP** — PR egri chizig'i ostidagi yuza: `R_k` va `P_k` — k-chegaradagi recall va precision.
- **SMOTE**: `x_i` ozchilik nuqtasi, `x_nn` uning k eng yaqin ozchilik qo'shnilaridan biri, `u` — tasodifiy son. Yangi nuqta ular orasidagi kesmada yotadi.
- **Optimal chegara**: `c_FP`, `c_FN` — xato narxlari. Ideal kalibrlangan modelda `t* = c_FP/(c_FP+c_FN)`. Bizda 1/51 ≈ 0.02.
- **Brier** — ehtimollar uchun o'rtacha kvadratik xato; kichikroq — yaxshiroq kalibratsiya.

Kichik misol: 1000 ta tranzaksiya, 10 ta firibgar. Hech narsa aniqlamasak: accuracy = 990/1000 = 0.99, recall = 0. 5 tasini tutib, 20 ta yolg'on signal bersak: precision = 5/25 = 0.2, recall = 0.5, xarajat = 20 + 50·5 = 270 (modelsiz: 500).

## 4. Bosqichma-bosqich kod

**1-qadam. Ma'lumot.** Yashirin logistik qoida bilan firibgarlik ehtimoli yaratiladi (summa, tun, tranzaksiyalar soni, masofa, chet el):
```python
z = -13.0 + 1.3*np.log(amount) + 2.0*night + 0.35*tx24 + 0.05*dist + 2.4*foreign
y = (rng.random(n) < 1/(1+np.exp(-z))).astype(int)
```
**2-qadam. Bo'lish.** `train_test_split(..., stratify=y)` — har bir qismda firibgarlik ulushi bir xil. 60/20/20 (train/validatsiya/test).

**3-qadam. ROC-AUC noldan.** AUC = tasodifiy musbatning skori tasodifiy manfiynikidan katta bo'lish ehtimoli. Reytinglar (ranks) orqali hisoblanadi; teng skorlarga o'rtacha rang beriladi:
```python
auc = (ranks[y==1].sum() - n1*(n1+1)/2) / (n1*n0)
```
**4-qadam. PR egri chizig'i va AP.** Skorlarni kamayish tartibida saralab, `tp`, `fp` kumulyativ yig'indilari olinadi; faqat noyob skorlar oxirida nuqta olinadi:
```python
p = tp/(tp+fp); r = tp/y.sum(); AP = np.sum(np.diff(np.r_[0, r]) * p)
```
**5-qadam. Oversampling.** Tasodifiy: musbat qatorlarni takrorlab tanlash. SMOTE: har bir musbat uchun k qo'shni topiladi, kesmadan yangi nuqta olinadi:
```python
new = P[base] + u * (P[nb] - P[base])
```
**6-qadam. Modellar.** LogReg (StandardScaler bilan), `class_weight="balanced"`, oversampled, SMOTE'langan va HistGB.

**7-qadam. Chegara.** Validatsiyada nomzod chegaralar orasida `1*FP + 50*FN` ni minimallashtiramiz, so'ng test'da baholaymiz. Chegarani test'da tanlamang!

**8-qadam. Sizish tekshiruvi.** Noto'g'ri: SMOTE butun ma'lumotda → CV. To'g'ri: har bir fold ichida faqat train qismiga SMOTE.

## 5. Natijalar va grafiklar

Test: 15 000 qator, 184 firibgarlik.

| Model | ROC-AUC | AP | Xarajat @0.5 | Xarajat (tanlangan chegara) |
|---|---|---|---|---|
| LogReg | 0.898 | 0.304 | 6705 | 3274 |
| LogReg balanced | 0.898 | 0.299 | 3551 | 3238 |
| LogReg SMOTE | 0.897 | 0.293 | 3482 | 3391 |
| HistGB | 0.879 | 0.196 | 6465 | 3846 |
| HistGB balanced | 0.887 | 0.194 | 3560 | 3355 |

Modelsiz xarajat — 7350. Hech narsa aniqlamaydigan model aniqligi 98.78%, oddiy LogReg 98.84%.

![PR va ROC](figures/pr_roc.png)

PR egri chizig'ida tasodifiy chiziq 0.012 da — modellarning afzalligi shu asosga nisbatan ko'rinadi. ROC'da esa uchala model bir-biriga yaqin va "a'lo" ko'rinadi: nomutanosiblikda ROC optimistik. LogReg va balanced ustma-ust tushadi: vaznlash **saralashni** o'zgartirmaydi.

![xarajat va chegara](figures/xarajat_chegara.png)

Xarajat egri chizig'i chegara 0.5 da yuqori, ~0.03 atrofida minimal. Validatsiya va test minimumlari yaqin.

![kalibratsiya](figures/kalibratsiya.png)

Oddiy LogReg diagonalga yaqin (o'rtacha bashorat 0.0115 vs haqiqiy 0.0123), balanced esa ehtimollarni ~20 barobar oshirib yuboradi (o'rtacha 0.235): Brier 0.0100 ga qarshi 0.1132 (log-log grafikda egri chiziq diagonaldan yuqoriga siljigan).

![SMOTE](figures/smote.png)

![sizish](figures/sizish.png)

SMOTE'ni CV'dan oldin qo'llasak (HistGB) AP 0.312, to'g'ri usulda 0.198: sintetik nuqtalar validatsiya musbatlarining "nusxalari" bo'lib, train'ga tushadi va model ularni yodlab oladi.

**Halol xulosa:** bu ma'lumotda vaznlash/oversampling/SMOTE oddiy modelga to'g'ri chegara qo'yishdan yaxshiroq natija bermadi (3238 vs 3274 — 184 musbatda bu shovqin).

## 6. Ko'p uchraydigan xatolar

1. **Accuracy'ga ishonish** — 98.8% "hech narsa qilmaydigan" modelda ham bor.
2. **SMOTE/oversampling'ni bo'lishdan oldin qo'llash** — test/validatsiyaga sizish, natija soxta baland.
3. **Test to'plamida chegara tanlash** — chegara validatsiyada tanlanadi.
4. **class_weight'dan keyin ehtimollarga ishonish** — ular kalibrlanmagan; kerak bo'lsa qayta kalibrlang (Platt, izotonik).
5. **Resampling'ni cheksiz yaxshi deb o'ylash** — ko'pincha chegarani siljitish yetarli.
6. **Juda kam musbat** — metrikalar shovqinli; ishonch oraliqlarini yoki takroriy CV ishlating.

## 7. Intervyu savollari

1. **Nega nomutanosib ma'lumotda accuracy yomon metrika?** Ko'pchilik sinfni taxmin qilish yuqori aniqlik beradi; ozchilikdagi xatolar yashirinadi.
2. **ROC-AUC va PR-AUC farqi?** ROC FPR'ni ishlatadi, u ko'p manfiylar tufayli kichik qoladi; PR precision'ni ishlatadi va yolg'on signallarga sezgir, shuning uchun nomutanosiblikda informativroq.
3. **SMOTE qanday ishlaydi va uning xavfi?** Musbat va uning qo'shnisi orasida interpolyatsiya. Xavf: shovqinni ko'paytirish, sizish (CV'dan oldin qo'llash), yuqori o'lchamda yomon ishlashi.
4. **class_weight ehtimollarga qanday ta'sir qiladi?** Ehtimollarni ozchilik tomon siljitadi — kalibratsiya buziladi.
5. **Chegarani qanday tanlaysiz?** Xato narxlari asosida validatsiyada xarajatni minimallashtirib; kalibrlangan modelda t* ≈ c_FP/(c_FP+c_FN).

## 8. Mashqlar

1. **(Oson)** `c_FN` ni 10, 50, 200 ga o'zgartirib, optimal chegara va xarajat qanday o'zgarishini kuzating. t* nazariyaga mos keladimi?
2. **(O'rta)** Random undersampling (ko'pchilikni kamaytirish) ni `random_oversample` kabi yozing va bir xil jadvalga qo'shing. Uni fold ichida qo'llang.
3. **(Qiyin)** Platt kalibratsiyasini (validatsiyada 1D logistik regressiya) `balanced` model skoriga qo'llang va Brier'ni oddiy modelniki bilan solishtiring. Keyin `n_fraud_train` ni 100 gacha kamaytirib, natijalar barqarorligini 20 ta seed'da o'lchang.

## 9. Xulosa va manbalar

Nomutanosiblikda asosiy ishlar: to'g'ri metrika (PR/AP), xarajatga asoslangan chegara, resampling'ni faqat train ichida qo'llash va kalibratsiyani unutmaslik. Murakkab resampling har doim ham foyda bermaydi — avval oddiy model + chegara bilan boshlang.

Manbalar: Chawla va boshq., "SMOTE: Synthetic Minority Over-sampling Technique" (JAIR, 2002); Saito & Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets" (PLOS ONE, 2015); scikit-learn hujjatlari: "Probability calibration".
