# 2026-12-09 — Chiziqli regressiya (normal tenglama, gradient tushish, Ridge)

Tanlov: yo'nalish 1 (Klassik ML) navbatda; chiziqli regressiya — barcha keyingi mavzular (logistik regressiya, neyron to'rlar, regulyarizatsiya) uchun poydevor.

## Bugun nima qilindi
NumPy'da chiziqli regressiyani uch usulda yozdim: normal tenglama, gradient tushish (gradient descent) va L2-regulyarizatsiyali Ridge. Diabetes ma'lumotlar to'plamida (442 qator, 10 belgi) scikit-learn bilan solishtirdim. 5 ta test yozildi va o'tdi; 4 ta grafik chizildi.

## Natijalar
| Model | Test MSE | R² |
|---|---|---|
| Normal tenglama (noldan) | 2848.31 | 0.4849 |
| sklearn LinearRegression | 2848.31 | 0.4849 |
| Gradient tushish (1000 epoch, lr=0.1) | 2843.01 | 0.4859 |
| Ridge α=0.1 (noldan) | 2814.77 | 0.4910 |
| sklearn Ridge | 2814.77 | 0.4910 |

- Noldan yozilgan va sklearn koeffitsiyentlari farqi: ~1.5e-12.
- Halol eslatma: 1000 epochdan keyin gradient tushish vazni normal tenglamadan maks. 15.8 ga farq qiladi (test MSE deyarli bir xil). Sabab: diabetes'dagi `s1`, `s2` belgilari kuchli korrelyatsiyalangan — yo'qotish sirti "tor vodiy" shakliga ega, shuning uchun konvergensiya sekin. Sintetik ma'lumotda (testda) farq <1e-3.
- Training 1 soniyadan kam.

## Nima uchun bu muhim
Chiziqli regressiya — real loyihalarda baseline model (narx, talab bashorati). Gradient tushish va regulyarizatsiya esa chuqur o'rganishdagi optimizatsiyaning asosi.

## Asosiy tushunchalar
- Normal tenglama: w = (XᵀX)⁻¹Xᵀy (amalda `solve` bilan)
- Gradient tushish va o'rganish tezligi (learning rate)
- Ridge / L2 regulyarizatsiya, multikollinearlik
- Standartlashni faqat train'da o'rganish (data leakage)
- MSE va R²

## Ertaga
Yo'nalish 2 (Deep Learning): perseptron va MLP'ni backpropagation bilan noldan yozish.
