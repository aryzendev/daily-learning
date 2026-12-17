# MLE va MAP: yo'qotish funksiyalari ehtimollikdan qanday chiqadi (2026-12-17)

MSE, kross-entropiya, Ridge va Lasso "tasodifiy tanlangan formulalar" emas — ular ehtimollik
modelidan kelib chiqadi. Buni NumPy'da noldan yozib, scikit-learn bilan solishtirib tekshiramiz.

## Ishga tushirish
```
pip install -r requirements.txt
python src/run.py          # raqamlar + figures/*.png (~10 soniya)
python -m pytest -q tests  # 6 ta test
```
## Tuzilma
- `src/mle_map.py` — Beta-Bernulli, Gauss NLL, OLS/Ridge (MAP), Lasso (ISTA), kross-entropiya va MAP logistik regressiya
- `src/run.py` — tajribalar va grafiklar
- `tests/` — numerik maksimum, gradient tekshiruvi, sklearn (Ridge, Lasso, LogisticRegression) bilan moslik
- `guide.pdf` — o'zbekcha o'rgatuvchi qo'llanma
