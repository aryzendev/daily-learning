# Progress

Navbatdagi yo'nalish: 2 (Deep Learning)

> 2026-12-10 dan boshlab repo Machine Learning va Deep Learning'ga bag'ishlanadi.
> Yo'nalishlar: 1 — Klassik ML, 2 — Deep Learning, 3 — Amaliy loyiha / matematik asos.

| Sana | Yo'nalish | Mavzu | Papka |
|------|-----------|-------|-------|
| 2026-12-09 | 1 (Algoritm va MT) | Stack kalkulyator (Shunting-yard) | [days/2026-12-09-stack-kalkulyator](days/2026-12-09-stack-kalkulyator) |
| 2026-12-09 | 2 (Kichik amaliy loyiha) | Todo CLI (argparse + JSON) | [days/2026-12-09-todo-cli](days/2026-12-09-todo-cli) |
| 2026-12-09 | 1 (Klassik ML) | Chiziqli regressiya (normal tenglama, GD, Ridge) | [days/2026-12-09-chiziqli-regressiya](days/2026-12-09-chiziqli-regressiya) |
| 2026-12-10 | 2 (Deep Learning) | MLP va backpropagation (NumPy'da noldan, autograd bilan tekshirilgan) | [days/2026-12-10-mlp-backprop](days/2026-12-10-mlp-backprop) |
| 2026-12-11 | 3 (Matematik asos) | Bias-variance dekompozitsiyasi (polinom + Ridge, tajribada tasdiqlangan) | [days/2026-12-11-bias-variance](days/2026-12-11-bias-variance) |
| 2026-12-12 | 1 (Klassik ML) | Logistik regressiya va metrikalar (GD + Nyuton noldan, precision/recall/F1/ROC-AUC, sklearn bilan solishtirilgan) | [days/2026-12-12-logistik-regressiya-metrikalar](days/2026-12-12-logistik-regressiya-metrikalar) |
| 2026-12-13 | 2 (Deep Learning) | Optimizatorlar: SGD, Momentum, Nesterov, RMSProp, Adam (NumPy'da noldan, torch.optim bilan 1e-6 aniqlikda mos) | [days/2026-12-13-optimizatorlar](days/2026-12-13-optimizatorlar) |
| 2026-12-14 | 3 (Amaliy loyiha) | Churn loyihasi: iflos ma'lumot → Pipeline → CV → test (LogReg CV AUC 0.817, test AUC 0.819) | [days/2026-12-14-churn-loyihasi](days/2026-12-14-churn-loyihasi) |
| 2026-12-15 | 1 (Klassik ML) | Qaror daraxti va Random Forest (Gini, bootstrap, OOB noldan; sklearn bilan 99.4% mos) | [days/2026-12-15-qaror-daraxti-random-forest](days/2026-12-15-qaror-daraxti-random-forest) |
| 2026-12-16 | 2 (Deep Learning) | Dropout va Batch Normalization (NumPy'da noldan; BN torch bilan 1e-10 mos, BN lr=0.3 da barqaror, oddiy tarmoq buziladi) | [days/2026-12-16-dropout-batchnorm](days/2026-12-16-dropout-batchnorm) |
| 2026-12-17 | 3 (Matematik asos) | MLE va MAP: MSE, kross-entropiya, Ridge, Lasso ehtimoliy modeldan (NumPy'da noldan; sklearn bilan 1e-8 dan yaxshi mos) | [days/2026-12-17-mle-map](days/2026-12-17-mle-map) |
| 2026-12-18 | 1 (Klassik ML) | k-means: Lloyd, k-means++, silhouette (NumPy'da noldan; sklearn bilan inertia 986.298 bir xil, k-means++ yaxshi yechim ulushi 0.94 vs 0.51) | [days/2026-12-18-kmeans](days/2026-12-18-kmeans) |
| 2026-12-19 | 2 (Deep Learning) | CNN: Conv2d, MaxPool2d, backprop (NumPy'da noldan; torch autograd bilan 1e-9 mos, test aniqligi CNN 97.0% (1898 param) vs MLP 98.7% (7510 param)) | [days/2026-12-19-cnn-konvolyutsiya](days/2026-12-19-cnn-konvolyutsiya) |
| 2026-12-20 | 3 (Matematik asos) | SVD va PCA: SVD xos vektorlar va quvvat usuli bilan noldan, Eckart–Young tajribada tasdiqlangan, PCA sklearn bilan 1e-8 dan yaxshi mos (95% dispersiya uchun 29/64 komponent) | [days/2026-12-20-svd-pca](days/2026-12-20-svd-pca) |
| 2026-12-21 | 1 (Klassik ML) | Gradient boosting: MSE va log-loss (Nyuton barglari) NumPy'da noldan; sklearn bilan test RMSE 1.563 vs 1.564, P(y=1) o'rtacha farq 0.003 | [days/2026-12-21-gradient-boosting](days/2026-12-21-gradient-boosting) |
| 2026-12-22 | 2 (Deep Learning) | Attention: scaled dot-product va multi-head self-attention NumPy'da noldan (forward+backward torch autograd bilan 1e-9 mos); eslab qolish vazifasida attention 100% vs bag baseline 35.3% | [days/2026-12-22-attention](days/2026-12-22-attention) |
| 2026-12-23 | 3 (Matematik asos) | Axborot nazariyasi: entropiya, kross-entropiya, KL, o'zaro axborot, barqaror log-softmax (NumPy'da noldan; scipy/sklearn bilan 1e-10 dan yaxshi mos; iris daraxt ildizi bilan bir xil axborot yutug'i) | [days/2026-12-23-axborot-nazariyasi](days/2026-12-23-axborot-nazariyasi) |
| 2026-12-24 | 1 (Klassik ML) | Naive Bayes: Gauss, Multinomial, Bernoulli NumPy'da noldan; sklearn bilan aniqlik bir xil (cancer 0.924, digits 0.896/0.861), ehtimol farqi 2e-15 | [days/2026-12-24-naive-bayes](days/2026-12-24-naive-bayes) |
| 2026-12-25 | 2 (Deep Learning) | RNN va LSTM: BPTT NumPy'da noldan (torch bilan 1e-9 mos); xotira vazifasida LSTM 6/6 seed o'rgandi, RNN 4/6; forget bias=3 hal qiluvchi (T=25: 1.00 vs 0.245 bias=1 da) | [days/2026-12-25-lstm](days/2026-12-25-lstm) |
| 2026-12-26 | 3 (Matematik asos) | Autograd: teskari rejimli avtomatik differensiallash NumPy'da noldan; 13 amal gradienti torch bilan 1e-16 mos, MLP loss egri chizig'i torch bilan 2e-16 mos, test aniqligi 0.950 (make_moons) | [days/2026-12-26-autograd](days/2026-12-26-autograd) |
| 2026-12-27 | 1 (Klassik ML) | SVM: dual masala + SMO (chiziqli va RBF yadro) va primal subgradient NumPy'da noldan; sklearn bilan decision farqi 8e-5, tayanch vektorlar to'plami bir xil (64/64), primal maqsad 33.5094 vs 33.5099 | [days/2026-12-27-svm](days/2026-12-27-svm) |
| 2026-12-28 | 2 (Deep Learning) | VAE: ELBO, reparametrizatsiya, KL (PyTorch; KL yopiq formulasi torch.distributions bilan 1e-12 mos; 2D latent: test MSE AE 0.0357 vs VAE 0.0385; β=4 da posterior kollaps, β=0.1–1 da 9–10 sinf qoplanadi) | [days/2026-12-28-vae](days/2026-12-28-vae) |
| 2026-12-29 | 3 (Matematik asos) | Bayes regressiyasi va MCMC: yopiq posterior + Metropolis-Hastings NumPy'da noldan; posterior o'rtacha Ridge bilan 5e-13 mos, MCMC R-hat ≤ 1.002, ESS izotrop 20 vs adaptiv 861, 95% oraliq qamrovi 0.940, evidence daraja 3 ni tanladi | [days/2026-12-29-bayes-mcmc](days/2026-12-29-bayes-mcmc) |
| 2026-12-30 | 1 (Klassik ML) | Lasso, Elastic Net va K-fold kross-validatsiya: koordinata tushishi NumPy'da noldan; sklearn bilan koeffitsient farqi 4e-10, test MSE OLS 8.66 vs Lasso 1-SE 3.84 (ideal ≈4), Elastic Net korrelyatsiyali guruhni teng taqsimlaydi; diabetes'da Lasso OLS'dan yaxshi emas (halol natija) | [days/2026-12-30-lasso-kross-validatsiya](days/2026-12-30-lasso-kross-validatsiya) |
| 2026-12-31 | 2 (Deep Learning) | Kichik Transformer: sababiy self-attention, MHA, pre-LN blok, pozitsion kodlash (PyTorch; attention torch SDPA/nn.MultiheadAttention bilan 1e-10 dan yaxshi mos; teskari aylantirish: sinusli 0.997, o'rganiladigan 1.000, pozitsiyasiz 0.005 exact; uzunlikka generalizatsiya yo'q) | [days/2026-12-31-mini-transformer](days/2026-12-31-mini-transformer) |
| 2027-01-01 | 3 (Amaliy loyiha) | Nomutanosib sinflar (firibgarlik 1.2%): PR/AP/ROC-AUC va SMOTE NumPy'da noldan (sklearn bilan farq 0.0), xarajatga asoslangan chegara (xarajat 6705 → 3274), class_weight kalibratsiyani buzadi (o'rtacha ehtimol 0.235 vs 0.012), SMOTE sizishi AP'ni 0.198 → 0.312 ga shishiradi | [days/2027-01-01-nomutanosib-sinflar](days/2027-01-01-nomutanosib-sinflar) |
| 2027-01-02 | 1 (Klassik ML) | k-NN va KD-daraxt: 3 metrika, vaznli ovoz, KD-daraxt NumPy'da noldan; sklearn bilan bashoratlar bir xil (wine test 0.963), shkalasiz 0.648; o'lchov la'nati: 2→200 o'lchovda aniqlik 0.933→0.622, KD-daraxt d≥12 da 94% masofani hisoblaydi | [days/2027-01-02-knn](days/2027-01-02-knn) |
