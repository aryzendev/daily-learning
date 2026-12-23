# 2026-12-23 — Axborot nazariyasi: entropiya, kross-entropiya, KL va o'zaro axborot

**Nega bu mavzu:** yo'nalish 3 (matematik asos) navbatda edi. MLE/MAP (12-17) kross-entropiya ehtimoldan chiqishini ko'rsatdi, qaror daraxtida (12-15) Gini ishlatdik, logistik regressiyada log-loss (12-12) bor edi. Bugun ularni bitta tilga — axborot nazariyasiga — bog'ladik.

## Bugun nima qilindi
Entropiya (entropy), kross-entropiya (cross-entropy), KL-divergensiya (Kullback–Leibler divergence), Jensen–Shannon, o'zaro axborot (mutual information), barqaror log-softmax va axborot yutug'i (information gain) NumPy'da noldan yozildi. Asosiy tenglik H(p,q) = H(p) + KL(p‖q) tekshirildi; to'g'ri va teskari KL ning farqi, softmax'ning sonli barqarorligi va digits'da piksellarning o'zaro axborotini tajribada ko'rdik. 5 ta test o'tdi.

## Natijalar
- Bernulli(0.3): H = 0.881 bit; kross-entropiya minimumi q = 0.301 da (≈ p).
- Testlar: entropiya/KL `scipy.stats.entropy` bilan 1e-12 gacha, softmax CE `sklearn.log_loss` bilan 1e-10 gacha, o'zaro axborot `mutual_info_score` bilan 1e-12 gacha mos.
- Iris, ildiz bo'linish: noldan topilgan axborot yutug'i sklearn `DecisionTreeClassifier(criterion="entropy")` bilan bir xil (ln3 − (2/3)ln2 = 0.6365 nat).
- Ikki cho'qqili p ni bitta Gauss bilan yaqinlashtirish: KL(p‖q) minimumi m=0, σ=3.10 (ikki cho'qqini "o'rtalaydi"); KL(q‖p) minimumi m=−3, σ=0.80 (bitta cho'qqini tanlaydi).
- Oddiy softmax-CE logit masshtabi 100 gacha chekli, 300 dan boshlab nan/inf; barqaror versiya 1500 gacha ham chekli.
- Digits: piksel–raqam o'zaro axboti 0 dan 0.320 nat gacha (eng informativ piksellar: 42, 26, 34); yorliq entropiyasi 2.302 nat (≈ ln10).
- Logistik model: kross-entropiya 0.693 (= ln2) → 0.207 (300 iteratsiya, toq/juft raqam).

**Halol eslatmalar:** (1) Iris testi birinchi variantda yiqildi: petal length va petal width setosa'ni bir xil mukammal ajratadi (teng yutuq), sklearn tasodifiy tartib bilan boshqasini tanladi; shuning uchun belgini emas, yutuq qiymatini solishtirdim. (2) sklearn entropiyani bitda (log2) hisoblaydi, men natural logda — bu birlik farqi ham birinchi urinishda xato berdi. (3) KL tajribasi panjara qidiruvi (grid search) bilan qilingan, aniq optimizatsiya emas. (4) O'zaro axborot piksellarni 0/1 ga ikkilashtirgandan keyin hisoblandi (bu tanlov natijaga ta'sir qiladi).

## Nima uchun bu muhim
Klassifikatsiyada kross-entropiya — standart yo'qotish, uni minimallashtirish modelni ma'lumot taqsimotiga KL bo'yicha yaqinlashtirish demak. VAE'da KL regulyarizator, distillyatsiyada o'qituvchi–o'quvchi KL, daraxtlarda axborot yutug'i, feature selection'da o'zaro axborot ishlatiladi. Log-sum-exp hiylasi har bir chuqur o'qitish kutubxonasida bor.

## Asosiy tushunchalar
- Entropiya — o'rtacha "ajablanish": H(p) = −Σ p log p.
- Kross-entropiya = entropiya + KL; p belgilangan bo'lsa, CE ni kamaytirish = KL ni kamaytirish = MLE.
- KL ≥ 0 (Gibbs), nosimmetrik; to'g'ri KL — mode-covering, teskari KL — mode-seeking.
- O'zaro axborot I(X;Y) = KL(P(x,y)‖P(x)P(y)); mustaqil bo'lsa 0.
- Log-sum-exp: maksimumni ayirib exp ning to'lib ketishidan saqlanish.

## Ertaga
Yo'nalish 1 — Klassik ML: SVM (marja, hinge loss va yadro hiylasi) yoki naive Bayes (bugungi ehtimol/axborot bilimiga tayanib).
