# Dropout va Batch Normalization (NumPy'da noldan)

```bash
pip install -r requirements.txt   # torch uchun: pip install torch --index-url https://download.pytorch.org/whl/cpu
cd src && python run.py           # tajribalar + grafiklar (taxminan 90 soniya, CPU)
cd .. && python -m pytest tests -q   # 8 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
Fayllar: `src/layers.py` (Linear, ReLU, Dropout, BatchNorm1d, Net, SGD, Adam), `src/run.py` (tajribalar), `figures/` (grafiklar), `run.log` (tajriba natijalari).
