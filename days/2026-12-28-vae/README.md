# Autoenkoder va variatsion autoenkoder (VAE) — PyTorch

```bash
pip install -r requirements.txt   # torch uchun: pip install torch --index-url https://download.pytorch.org/whl/cpu
cd src && python run.py           # tajribalar + grafiklar (~40 soniya, CPU)
cd .. && python -m pytest tests -q   # 5 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
Fayllar: `src/vae.py` (AE, VAE, KL, ELBO, o'qitish, metrikalar), `src/run.py` (tajribalar), `natijalar.json`, `figures/`, `run.log`.
