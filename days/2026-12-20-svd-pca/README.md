# SVD va PCA: chiziqli algebra asosi (2026-12-20)

SVD'ni NumPy'da noldan (xos vektorlar va quvvat usuli bilan) yozamiz, Eckart–Young teoremasini
tajribada tekshiramiz va PCA'ni SVD orqali qurib, scikit-learn bilan solishtiramiz.

## Ishga tushirish
```
pip install -r requirements.txt
python src/run.py          # raqamlar + figures/*.png (~3 soniya)
python -m pytest -q tests  # 7 ta test
```
## Tuzilma
- `src/svd_pca.py` — `svd_eigh`, `power_iteration_svd`, `low_rank`, `pinv_solve`, `PCA`
- `src/run.py` — tajribalar va grafiklar
- `tests/` — ortonormallik, numpy/sklearn bilan moslik, Eckart–Young xatosi, dekorrelyatsiya
- `report.md`, `guide.md`, `guide.pdf` — hisobot va o'zbekcha qo'llanma
