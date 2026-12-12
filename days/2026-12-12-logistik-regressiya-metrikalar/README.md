# Logistik regressiya va klassifikatsiya metrikalari (2026-12-12)

Logistik regressiyani NumPy'da noldan yozamiz (gradient tushish va Nyuton usuli), precision/recall/F1/ROC-AUC
metrikalarini o'zimiz hisoblaymiz va scikit-learn bilan solishtiramiz.

## Ishga tushirish
```
pip install -r requirements.txt
cd src && python run.py     # natijalar + figures/*.png (~2 soniya)
cd .. && python -m pytest -q tests   # 7 ta test
```
## Tuzilma
- `src/logreg.py` — sigmoid, yo'qotish, gradient, GD va Nyuton, metrikalar, ROC/AUC
- `src/run.py` — tajribalar va grafiklar
- `tests/` — sonli gradient, sklearn bilan moslik, metrikalar, leakage tekshiruvi
- `report.md`, `guide.md` / `guide.pdf` — hisobot va o'zbekcha qo'llanma
