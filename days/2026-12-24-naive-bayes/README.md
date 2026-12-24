# Naive Bayes noldan (2026-12-24)

Gauss, Multinomial va Bernoulli Naive Bayes NumPy'da noldan; scikit-learn bilan solishtirilgan.

## Ishga tushirish
```
pip install -r requirements.txt
cd src && python run.py              # natijalar + figures/*.png (~2 soniya)
cd .. && python -m pytest -q tests   # 7 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
## Tuzilma
- `src/naive_bayes.py` — GaussianNB, MultinomialNB, BernoulliNB, logsumexp
- `src/run.py` — tajribalar va grafiklar
- `tests/test_naive_bayes.py` — qo'lda hisob, shakllar, sklearn bilan moslik, aniqlik, Laplas
- `report.md`, `guide.md` / `guide.pdf` — hisobot va o'zbekcha qo'llanma
