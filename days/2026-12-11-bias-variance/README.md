# Bias-variance dekompozitsiyasi (2026-12-11)

Polinomial regressiya va Ridge yordamida xatoning `bias² + variance + shovqin` ga ajralishini
NumPy'da noldan, ko'p marta takrorlangan tajriba orqali o'lchaymiz.

## Ishga tushirish
```
pip install -r requirements.txt
python src/run.py          # jadval + figures/*.png (~4 soniya)
python -m pytest -q tests  # 6 ta test
```
## Tuzilma
- `src/bias_variance.py` — ma'lumot generatori, Legendre bazisi, Ridge, `tajriba()`
- `src/run.py` — grafiklar va solishtirma
- `tests/` — shakllar, dekompozitsiya yig'indisi, scikit-learn bilan moslik va h.k.
- `guide.pdf` — o'zbekcha o'rgatuvchi qo'llanma
