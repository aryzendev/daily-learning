# MLP va backpropagation — NumPy'da noldan (2026-12-10)

Ko'p qatlamli perseptron (MLP) va orqaga tarqatish (backpropagation) NumPy'da noldan yozilgan, natija PyTorch autograd va scikit-learn bilan solishtirilgan. Ma'lumot: `sklearn.datasets.load_digits` (8x8 raqamlar).

## Ishga tushirish
```
pip install -r requirements.txt   # torch uchun: --index-url https://download.pytorch.org/whl/cpu
python src/run.py                 # ~6 soniya, figures/ ga grafiklar yoziladi
python -m pytest -q tests
```
## Tuzilma
- `src/mlp.py` — NumPy MLP (forward, backward, SGD)
- `src/torch_mlp.py` — PyTorch versiyasi
- `src/data.py` — ma'lumotni yuklash va standartlashtirish
- `guide.md` / `guide.pdf` — o'quv qo'llanma
