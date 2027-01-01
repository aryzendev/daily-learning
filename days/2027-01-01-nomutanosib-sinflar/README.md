# Nomutanosib sinflar: firibgarlikni aniqlash — end-to-end loyiha

Sintetik karta tranzaksiyalari (firibgarlik ~1.2%) → accuracy paradoksi → PR/ROC/AP (NumPy'da noldan) →
class_weight, tasodifiy oversampling, SMOTE (noldan) → xarajatga asoslangan chegara → kalibratsiya → SMOTE sizishi.

```bash
pip install -r requirements.txt
python src/run.py            # ~5 soniya, figures/ va results.json yoziladi
python src/formulalar.py     # formulalar.png
python -m pytest -q tests    # 5 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
