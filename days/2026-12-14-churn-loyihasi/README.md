# Mijoz ketishini (churn) bashorat qilish — end-to-end loyiha

Sintetik "iflos" ma'lumot → tozalash → sklearn Pipeline → kross-validatsiya → chegara tanlash → test → talqin.

```bash
pip install -r requirements.txt
python src/run.py          # ~4 soniya, grafiklar figures/ ga yoziladi
python -m pytest -q tests  # 5 ta test
python ../../tools/build_pdf.py guide.md   # guide.pdf
```
