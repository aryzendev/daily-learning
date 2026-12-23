# Axborot nazariyasi: entropiya, kross-entropiya, KL, o'zaro axborot (2026-12-23)

Yo'qotish funksiyalari va qaror daraxti mezonlarining umumiy ildizi — axborot nazariyasi. NumPy'da noldan yozib, scipy/scikit-learn bilan solishtirildi.

## Ishga tushirish
```
pip install -r requirements.txt
python src/run.py          # raqamlar + figures/*.png (~5 soniya)
python -m pytest -q tests  # 5 ta test
```
## Tuzilma
- `src/info.py` — entropiya, kross-entropiya, KL, JS, o'zaro axborot, barqaror log-softmax, axborot yutug'i
- `src/run.py` — tajribalar va grafiklar
- `tests/` — scipy/sklearn bilan moslik, H(p,q)=H(p)+KL, barqarorlik, iris daraxt ildizi
- `guide.pdf` — o'zbekcha o'rgatuvchi qo'llanma
