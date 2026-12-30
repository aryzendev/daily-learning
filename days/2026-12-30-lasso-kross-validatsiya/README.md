# Lasso, Elastic Net va kross-validatsiya (2026-12-30)

Koordinata tushishi bilan Lasso/Elastic Net, regulyarizatsiya yo'li va K-fold CV NumPy'da noldan; scikit-learn bilan solishtirilgan.

## Ishga tushirish
```
pip install -r requirements.txt
cd src && python run.py              # natijalar + figures/*.png (~2 soniya)
cd .. && python -m pytest -q tests   # 7 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
## Tuzilma
- `src/lasso.py` — soft_threshold, ElasticNetCD, lasso_path, kfold_indices, cv_path, select_alpha
- `src/run.py` — tajribalar va grafiklar
- `tests/test_lasso.py` — sklearn bilan moslik, KKT, alpha_max, K-fold, CV
- `report.md`, `guide.md` / `guide.pdf` — hisobot va o'zbekcha qo'llanma
