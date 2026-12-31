# Kichik Transformer (decoder-only) noldan — PyTorch

```bash
pip install -r requirements.txt   # torch uchun: pip install torch --index-url https://download.pytorch.org/whl/cpu
cd src && python run.py           # tajribalar + grafiklar (~2 daqiqa, CPU)
cd .. && python -m pytest tests -q   # 6 ta test (~10 soniya)
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
Fayllar: `src/transformer.py` (attention, MHA, blok, model, o'qitish, baholash), `src/run.py` (tajribalar), `natijalar.json`, `figures/`, `run.log`.
