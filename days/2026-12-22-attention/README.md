# Attention: scaled dot-product va multi-head self-attention (NumPy'da noldan)

```bash
pip install -r requirements.txt   # torch uchun: pip install torch --index-url https://download.pytorch.org/whl/cpu
cd src && python run.py           # tajribalar + grafiklar (~20 soniya, CPU)
cd .. && python -m pytest tests -q   # 6 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
Fayllar: `src/attention.py` (softmax, SDPA forward/backward, MultiHeadSelfAttention), `src/model.py` (kalit-qiymat vazifasi, PyTorch modellari), `src/run.py` (tajribalar), `figures/`, `run.log`.
