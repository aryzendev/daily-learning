# Stack kalkulyator (Shunting-yard)

Matn ko'rinishidagi arifmetik ifodani (`2 + 3 * (4 - 1)`) hisoblaydigan kichik dastur.
Operatorlar: `+ - * / ^`, qavslar, o'nli sonlar, unar minus.

## Ishga tushirish

```bash
python3 src/calc.py "2 + 3 * (4 - 1)"   # 11
python3 src/calc.py "2^3^2"             # 512
```

## Testlar

```bash
pip install pytest
python3 -m pytest -q
```

Faqat standart kutubxona ishlatiladi (testlar uchun `pytest`).
