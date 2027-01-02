# k eng yaqin qo'shni (k-NN) va KD-daraxt (2027-01-02)

k-NN (uch metrika, vaznli ovoz) va KD-daraxt NumPy'da noldan; scikit-learn bilan solishtirilgan; o'lchov la'nati tajribada ko'rsatilgan.

## Ishga tushirish
```
pip install -r requirements.txt
cd src && python run.py              # natijalar + figures/*.png (~10 soniya)
cd .. && python -m pytest -q tests   # 6 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
## Tuzilma
- `src/knn.py` — pairwise_dist, KNNClassifier, KDTree
- `src/run.py` — tajribalar va grafiklar
- `tests/test_knn.py` — scipy/sklearn bilan moslik, KD-daraxt to'g'riligi va tejamkorligi
- `report.md`, `guide.md` / `guide.pdf` — hisobot va o'zbekcha qo'llanma
