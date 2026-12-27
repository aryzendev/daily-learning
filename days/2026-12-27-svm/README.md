# SVM noldan (2026-12-27)

Tayanch vektorlar mashinasi (SVM): dual masala + SMO (yadro bilan) va primal subgradient NumPy'da noldan; scikit-learn `SVC` bilan solishtirilgan.

## Ishga tushirish
```
pip install -r requirements.txt
cd src && python run.py              # natijalar + figures/*.png (~2 soniya)
cd .. && python -m pytest -q tests   # 7 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
## Tuzilma
- `src/svm.py` — yadrolar, SMO asosidagi `SVC`, primal subgradient SVM
- `src/run.py` — tajribalar va grafiklar
- `tests/test_svm.py` — qo'lda hisob, dual cheklovlar, yadro xossalari, sklearn bilan moslik, primal=dual
- `report.md`, `guide.md` / `guide.pdf` — hisobot va o'zbekcha qo'llanma
