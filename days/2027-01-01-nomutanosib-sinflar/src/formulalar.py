"""Qo'llanma uchun asosiy formulalarni PNG qiladi (matplotlib mathtext)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F = [
    r"$\mathrm{Precision}=\frac{TP}{TP+FP},\quad \mathrm{Recall}=\frac{TP}{TP+FN}$",
    r"$AP=\sum_k (R_k-R_{k-1})\,P_k$",
    r"$x_{yangi}=x_i+u\,(x_{nn}-x_i),\quad u\sim U(0,1)$",
    r"$t^*=\arg\min_t\;\left[c_{FP}\cdot FP(t)+c_{FN}\cdot FN(t)\right]$",
    r"$\mathrm{Brier}=\frac{1}{n}\sum_i (p_i-y_i)^2$",
]
fig = plt.figure(figsize=(7, 0.85 * len(F)))
for i, f in enumerate(F):
    fig.text(0.5, 1 - (i + 0.5) / len(F), f, ha="center", va="center", fontsize=17)
fig.savefig(Path(__file__).parent.parent / "figures" / "formulalar.png", dpi=150)
