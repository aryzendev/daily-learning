# Autograd noldan: teskari rejimli avtomatik differensiallash (2026-12-26)

Zanjir qoidasi asosida NumPy'da mini-autograd yozildi va torch.autograd hamda sonli gradient bilan tekshirildi.

## Ishga tushirish
```
pip install -r requirements.txt   # torch: pip install torch --index-url https://download.pytorch.org/whl/cpu
python src/run.py          # raqamlar + figures/*.png (~2 soniya)
python -m pytest -q tests  # 6 ta test
```
## Tuzilma
- `src/autograd.py` — Tensor, amallar, backward, cross_entropy, numerical_grad, MLP
- `src/run.py` — tajribalar va grafiklar
- `tests/` — qo'lda hisob, gradient yig'ilishi, sonli gradient, torch bilan moslik, barqarorlik, MLP o'qishi
- `guide.pdf` — o'zbekcha o'rgatuvchi qo'llanma
