# CNN: konvolyutsiya, max-pooling va backprop (NumPy'da noldan)

```bash
pip install -r requirements.txt   # torch uchun: pip install torch --index-url https://download.pytorch.org/whl/cpu
cd src && python run.py           # tajribalar + grafiklar (~20 soniya, CPU)
cd .. && python -m pytest tests -q   # 5 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
Fayllar: `src/cnn.py` (Conv2d, MaxPool2d, ReLU, Flatten, Linear, Adam), `src/run.py` (tajribalar), `figures/`, `run.log`.
