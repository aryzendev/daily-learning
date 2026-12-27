<div class="cover" markdown="1">

# Tayanch vektorlar mashinasi (SVM) — noldan

**Sana:** 2026-12-27 · **Daraja:** o'rta · **O'qish vaqti:** ~45 daqiqa

Klassik ML, NumPy + scikit-learn

</div>

## 1. Kirish
Aytaylik, bank mijozlarini "to'lovga layoqatli / layoqatsiz" deb ikki sinfga ajratamiz. Ikki sinfni ajratadigan ko'plab chiziqlar bo'lishi mumkin. **Tayanch vektorlar mashinasi (Support Vector Machine, SVM)** ularning ichidan eng "xavfsizini" tanlaydi: ikkala sinfdan eng uzoq turadigan chiziqni.

## 2. Intuitsiya
Ikki guruh nuqta orasiga ko'cha qurayotganingizni tasavvur qiling. Ko'cha qancha keng bo'lsa, yangi nuqta uchun xato qilish xavfi shuncha kam. Ko'chaning kengligi — **marjin (margin)**. Ko'cha chetida turgan nuqtalar **tayanch vektorlar (support vectors)** deyiladi: boshqa nuqtalarni olib tashlasak ham chegara o'zgarmaydi, faqat shular chegarani "ushlab" turadi.

Ma'lumot aralashib ketgan bo'lsa, ba'zi nuqtalarga ko'chaga kirishga ruxsat beramiz, lekin jarima to'laymiz (**yumshoq marjin**, parametr C). Chiziq yetmasa, nuqtalarni yuqori o'lchamga "ko'tarib" ajratamiz — buni **yadro hiylasi (kernel trick)** arzon qiladi.

## 3. Matematika
Belgilar: `y ∈ {−1,+1}` — sinf, `w` — og'irliklar, `b` — siljish, `C` — jarima koeffitsiyenti.

**Primal masala (yumshoq marjin):**

`min  ½‖w‖² + C · Σᵢ max(0, 1 − yᵢ(w·xᵢ + b))`

Birinchi had marjinni kengaytiradi (marjin = 2/‖w‖), ikkinchi had — **hinge yo'qotish (hinge loss)** — marjinni buzgan nuqtalarni jazolaydi. Bu aynan L2-regulyarizatsiyali yo'qotish.

**Dual masala:**

`min  ½ αᵀQα − Σαᵢ,   0 ≤ αᵢ ≤ C,   Σ αᵢyᵢ = 0,   Qᵢⱼ = yᵢyⱼ K(xᵢ,xⱼ)`

`αᵢ` — har bir nuqta uchun "ovoz"; `αᵢ>0` bo'lsa nuqta tayanch vektor. Bashorat: `f(x) = Σ αᵢyᵢ K(xᵢ,x) + b`. Chiziqli yadroda `w = Σ αᵢyᵢxᵢ`.

**Yadrolar:** chiziqli `K = a·b`; RBF `K = exp(−γ‖a−b‖²)` — γ katta bo'lsa ta'sir doirasi tor.

**Mini hisob.** `x=−1 (y=−1)`, `x=+1 (y=+1)`. Σαy=0 dan α₁=α₂=α. Dual: `½α²(1+1+2)−2α = 2α²−2α`, minimum `α=0.5`. Demak `w = 0.5·(+1)·1 + 0.5·(−1)·(−1) = 1`, `b=0`: chegara x=0, marjin 2. (Bu testda tekshirilgan.)

**SMO g'oyasi.** Shart Σαy=0 tufayli bitta αni yolg'iz o'zgartirib bo'lmaydi. Shuning uchun ikkitasini birga yangilaymiz: `αᵢ += yᵢt`, `αⱼ −= yⱼt`. Maqsad t bo'yicha parabola, uning minimumi `t = b/a` (a = Kᵢᵢ+Kⱼⱼ−2Kᵢⱼ), keyin [0,C] qutisiga qirqamiz. Juftni "eng ko'p KKT'ni buzayotgan" nuqtalardan tanlaymiz.

## 4. Bosqichma-bosqich kod
**1-qadam: yadro.** RBF uchun ‖a−b‖² = ‖a‖²+‖b‖²−2a·b ni matritsa ko'paytmasi bilan hisoblaymiz:
```python
d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
K = np.exp(-gamma * np.maximum(d2, 0))
```
**2-qadam: tayyorgarlik.** `Q = y yᵀ ⊙ K`, `alpha = 0`, gradient `G = Qα − 1 = −1`.

**3-qadam: ishchi juft.** `score = −y·G`. `i` = I_up ichida eng katta score, `j` = I_low ichida eng katta kamayish `b²/a` beradigani. `max score − min score < tol` bo'lsa — KKT bajarilgan, to'xtaymiz.
```python
t = min(b/a, tmax(alpha[i], y[i]), tmax(alpha[j], -y[j]))
alpha[i] += y[i]*t;  alpha[j] -= y[j]*t
G += Q[:, i]*(y[i]*t) + Q[:, j]*(-y[j]*t)
```
**4-qadam: bias.** Erkin tayanch vektorlar (0<α<C) uchun `b = −yᵢGᵢ` ning o'rtachasi.

**5-qadam: bashorat.** `f(x) = K(x, SV) @ (αy)[SV] + b`; ishora sinfni beradi.

**6-qadam: primal tekshiruv.** Chiziqli holda subgradient tushish: marjin buzgan nuqtalar to'plami `V` uchun `∇w = w − CΣ_{V} yᵢxᵢ`, `∇b = −CΣ_{V} yᵢ`, qadam `lr/√epoch`.

## 5. Natijalar va grafiklar
| Tajriba | Noldan | sklearn |
|---|---|---|
| Chiziqli test acc | 0.883 | 0.883 |
| Moons RBF test acc | 0.956 | 0.956 |
| Moons max decision farqi | 8.4e-5 | — |
| Tayanch vektorlar (moons) | 64 | 64 |
| Primal maqsad: SMO / subgradient | 33.5094 / 33.5099 | — |

![chiziqli](figures/chiziqli_primal_dual.png)

*Chap: SMO chegarasi va tayanch vektorlar (doira bilan). O'ng: subgradient primal maqsadi SMO yechimi qiymatiga yaqinlashadi — primal va dual bir xil optimum.*

![moons](figures/qaror_chegarasi_moons.png)

![C va gamma](figures/C_gamma_tasiri.png)

*C kichik yoki γ kichik → underfit (tekis chegara, ko'p SV). C va γ juda katta (pastki o'ng) → train 1.00, test pasayadi: overfit, chegara alohida nuqtalar atrofida o'raladi.*

![cm](figures/chalkashlik.png)

*Digits 3 vs 8: xatosiz. Bu juftlik oson, shuning uchun u modelning kuchini emas, to'g'ri ishlashini ko'rsatadi.*

## 6. Ko'p uchraydigan xatolar
- **Normallashtirmaslik.** RBF masofaga tayanadi; shkalasi katta belgi hamma narsani bosib ketadi. `StandardScaler` ni faqat train'da moslang (aks holda ma'lumot sizib chiqishi — data leakage).
- **C va γ ni test bo'yicha tanlash.** Kross-validatsiya ishlating.
- **Katta n da kernel SVM.** Xotira O(n²), vaqt taxminan O(n²–n³): yuz minglab nuqtada chiziqli SVM yoki boshqa model.
- **y ni {0,1} qoldirish.** Formulalar {−1,+1} ni kutadi.
- **Ehtimol deb o'ylash.** `f(x)` — ehtimol emas, chegaragacha masofa.

## 7. Intervyu savollari
1. **Tayanch vektor nima?** α>0 bo'lgan nuqta; marjin chegarasida yoki ichida/narigi tomonda turadi. Faqat shular yechimni belgilaydi.
2. **C nimani boshqaradi?** Marjin kengligi va xatoga jarima o'rtasidagi muvozanat: katta C — qattiq, overfit xavfi; kichik C — yumshoq, underfit xavfi.
3. **Kernel trick nima?** Yuqori o'lchamli φ(x) ni aniq hisoblamay, φ(a)·φ(b)=K(a,b) ni to'g'ridan-to'g'ri hisoblash. Dual shaklda x faqat skalyar ko'paytmada qatnashadi.
4. **Hinge va logistik yo'qotish farqi?** Hinge marjindan tashqari nuqtalarda aniq nol (siyrak yechim); logistik hech qachon nol emas va ehtimol beradi.
5. **Nega dual yechamiz?** Yadroni qo'llash imkonini beradi va yechim siyrak (faqat tayanch vektorlar).

## 8. Mashqlar
1. **(Oson)** `run.py` da `C` ni 0.01…1000 oraliqda o'zgartiring, tayanch vektorlar sonining C ga bog'liqligi grafigini chizing.
2. **(O'rta)** Polinomial yadro `K=(a·b+1)^d` qo'shing va sklearn `kernel="poly"` bilan solishtiring.
3. **(Qiyin)** 10 sinfli digits uchun "bittaga qarshi bittasi" (one-vs-one) usulini yozing va `GridSearchCV` bilan olingan C, γ bilan solishtiring.

## 9. Xulosa va manbalar
SVM — marjinni maksimallashtirish; yechim faqat tayanch vektorlarda; yadro chiziqsiz chegara beradi; SMO dual masalani tez yechadi. Bugun noldan yozilgan versiya sklearn bilan 1e-4 aniqlikda mos keldi.

Manbalar: Platt, "Sequential Minimal Optimization" (1998); Fan, Chen, Lin, "Working set selection using second order information" (2005); scikit-learn hujjatlari, SVM bo'limi.
