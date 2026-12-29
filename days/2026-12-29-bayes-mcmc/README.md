# Bayes regressiyasi va MCMC (Metropolis-Hastings) noldan (2026-12-29)

Chiziqli regressiyada parametrning bitta qiymati emas, butun posterior taqsimotini topamiz:
yopiq (konjugat) yechim va Metropolis-Hastings MCMC bilan, ikkalasini solishtirib.

## Ishga tushirish
```
pip install -r requirements.txt
python src/run.py          # raqamlar + figures/*.png (~30 soniya)
python -m pytest -q tests  # 7 ta test
```
## Tuzilma
- `src/bayes.py` — posterior, bashorat taqsimoti, evidence, Metropolis-Hastings (adaptiv kovariatsiya), ESS, R-hat
- `src/run.py` — tajribalar va grafiklar
- `tests/` — Ridge/scipy bilan moslik, MCMC vs analitik, R-hat, qamrov
- `guide.pdf` — o'zbekcha o'rgatuvchi qo'llanma
