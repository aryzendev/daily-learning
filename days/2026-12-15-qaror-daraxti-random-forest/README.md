# Qaror daraxti va Random Forest (2026-12-15)

Gini bo'yicha qaror daraxti (decision tree) va random forest (bootstrap + OOB + belgilar muhimligi) NumPy'da noldan, scikit-learn bilan solishtirilgan.

## Ishga tushirish
```
pip install -r requirements.txt
cd src && python run.py              # natijalar + figures/*.png (~3 soniya)
cd .. && python -m pytest -q tests   # 8 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf (weasyprint, markdown kerak)
```
## Tuzilma
- `src/tree.py` — gini, best_split, DecisionTree, RandomForest
- `src/run.py` — tajribalar va grafiklar
- `tests/test_tree.py` — gini, bo'linish, shakllar, overfitting, sklearn bilan moslik, OOB, takrorlanuvchanlik
- `report.md`, `guide.md` / `guide.pdf` — hisobot va o'zbekcha qo'llanma
