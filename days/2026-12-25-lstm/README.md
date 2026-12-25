# RNN va LSTM: BPTT (NumPy'da noldan)

```bash
pip install -r requirements.txt   # torch uchun: pip install torch --index-url https://download.pytorch.org/whl/cpu
cd src && python run.py           # tajribalar + grafiklar (~2.5 daqiqa, CPU)
cd .. && python -m pytest tests -q   # 6 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
Fayllar: `src/lstm.py` (RNN, LSTM, BPTT), `src/task.py` (xotira vazifasi, Adam, tasniflagich), `src/run.py` (tajribalar), `figures/`, `run.log`.
