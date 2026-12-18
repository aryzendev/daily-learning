# k-means klasterlash (2026-12-18)

k-means (Lloyd algoritmi), k-means++ boshlang'ich tanlovi va silhouette koeffitsiyenti NumPy'da noldan, scikit-learn bilan solishtirilgan.

## Ishga tushirish
```
pip install -r requirements.txt
cd src && python run.py              # natijalar + figures/*.png (~2 soniya)
cd .. && python -m pytest -q tests   # 7 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
## Tuzilma
- `src/kmeans.py` — sqdist, k-means++, KMeans, silhouette
- `src/run.py` — tajribalar va grafiklar
- `tests/test_kmeans.py` — masofa, markaz = o'rtacha, inertia monotonligi, sklearn bilan moslik, silhouette, takrorlanuvchanlik
- `report.md`, `guide.md` / `guide.pdf` — hisobot va o'zbekcha qo'llanma
