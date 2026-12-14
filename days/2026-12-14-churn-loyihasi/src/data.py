"""Sintetik, "iflos" mijoslar (churn) ma'lumotlar to'plamini yaratish.

Haqiqiy loyihalardagi muammolarni ataylab qo'shamiz: yetishmayotgan qiymatlar (NaN),
chetga chiqqan qiymatlar (outlier), kategorik ustunlar, nomutanosib sinflar va takroriy qatorlar.
"""
import numpy as np
import pandas as pd


def make_churn_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 73, n).astype(float)             # necha oydan beri mijoz
    contract = rng.choice(["oylik", "yillik", "2-yillik"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["fiber", "dsl", "yo'q"], n, p=[0.45, 0.35, 0.20])
    monthly = 20 + 35 * (internet == "fiber") + 18 * (internet == "dsl") + rng.normal(0, 6, n)
    support_calls = rng.poisson(1.5, n).astype(float)         # qo'llab-quvvatga qo'ng'iroqlar
    # Haqiqiy (yashirin) qoida: churn ehtimoli
    z = (-0.5 - 0.045 * tenure + 0.022 * (monthly - 50) + 0.45 * support_calls
         + 1.3 * (contract == "oylik") - 0.9 * (contract == "2-yillik")
         + 0.5 * (internet == "fiber"))
    p = 1 / (1 + np.exp(-z))
    churn = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({"tenure": tenure, "contract": contract, "internet": internet,
                       "monthly_charges": monthly, "support_calls": support_calls, "churn": churn})
    # --- ma'lumotni "ifloslash" ---
    for col, frac in [("tenure", 0.05), ("monthly_charges", 0.08), ("support_calls", 0.04)]:
        df.loc[rng.random(n) < frac, col] = np.nan
    out = rng.random(n) < 0.01
    df.loc[out, "monthly_charges"] = df.loc[out, "monthly_charges"] * 20   # xato kiritilgan qiymat
    df.loc[rng.random(n) < 0.03, "contract"] = None
    df = pd.concat([df, df.sample(40, random_state=seed)], ignore_index=True)  # takroriy qatorlar
    return df


def clean(df):
    """Takrorlarni olib tashlash. (Imputatsiya/masshtablash pipeline ichida — leakage bo'lmasligi uchun.)"""
    return df.drop_duplicates().reset_index(drop=True)
