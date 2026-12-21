# Gradient Boosting noldan (2026-12-21)

Gradient boosting (regressiya — MSE, klassifikatsiya — log-loss + Nyuton barglari) NumPy'da noldan; scikit-learn bilan solishtirilgan.

## Ishga tushirish
```
pip install -r requirements.txt
cd src && python run.py              # natijalar + figures/*.png (~8 soniya)
cd .. && python -m pytest -q tests   # 7 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf (markdown, weasyprint kerak)
```
## Tuzilma
- `src/gboost.py` — RegTree, GBRegressor, GBClassifier
- `src/run.py` — tajribalar va grafiklar
- `tests/test_gboost.py` — bo'linish, shakllar, loss kamayishi, sklearn bilan moslik, takrorlanuvchanlik
- `report.md`, `guide.md` / `guide.pdf` — hisobot va o'zbekcha qo'llanma
