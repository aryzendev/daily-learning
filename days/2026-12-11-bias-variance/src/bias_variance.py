"""Bias-variance dekompozitsiyasi: polinomial regressiya + Ridge, NumPy'da noldan.

Asosiy g'oya: bir xil jarayondan ko'p marta (R marta) yangi o'quv to'plami
olamiz, har birida model o'qitamiz va test nuqtalarida bashoratlarni
solishtiramiz. Shunda kutilgan xato (expected error) uchta qismga ajraladi:
    E[(y - f_hat)^2] = bias^2 + variance + shovqin (sigma^2)
"""
import numpy as np

SIGMA = 0.3  # shovqin (noise) standart og'ishi


def haqiqiy_funksiya(x):
    """Biz o'rganmoqchi bo'lgan 'haqiqat': f(x) = sin(2*pi*x)."""
    return np.sin(2 * np.pi * x)


def namuna_ol(n, rng, sigma=SIGMA):
    """Stratifikatsiyalangan x: [0,1] n ta bo'lakka bo'linib, har biridan bittadan tasodifiy nuqta.

    Sof tasodifiy U(0,1) da nuqtalar orasida katta bo'shliqlar qolib, yuqori
    darajali polinom shu bo'shliqlarda keskin tebranadi (Runge effekti) va
    tajriba ommaviy portlashlar bilan buziladi. y = f(x) + shovqin.
    """
    x = (np.arange(n) + rng.uniform(0, 1, n)) / n
    y = haqiqiy_funksiya(x) + rng.normal(0, sigma, n)
    return x, y


def vandermonde(x, daraja):
    """Legendre ko'phadlar bazisi P_0..P_daraja (x ni [-1,1] ga siljitamiz).

    Oddiy 1, x, x^2, ... bazisi yuqori darajada juda yomon shartlangan
    (ill-conditioned) bo'ladi; Legendre bazisi xuddi shu ko'phadlar fazosini
    beradi, lekin son jihatdan barqaror. P_0 = 1 (bias ustuni).
    """
    z = 2 * np.asarray(x) - 1
    return np.polynomial.legendre.legvander(z, daraja)


def ridge_fit(X, y, lam=0.0):
    """Ridge yechimi: w = (X^T X + lam*I')^-1 X^T y. Bias (1-ustun) jazolanmaydi."""
    if lam == 0.0:  # oddiy eng kichik kvadratlar (minimal normali yechim)
        return np.linalg.lstsq(X, y, rcond=None)[0]
    I = np.eye(X.shape[1])
    I[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + lam * I, X.T @ y)


def bashorat(w, x, daraja):
    return vandermonde(x, daraja) @ w


def tajriba(daraja, lam=0.0, n_train=25, R=300, x_test=None, seed=0):
    """R ta mustaqil o'quv to'plamida o'qitib, bias^2, variance va test MSE ni hisoblaydi."""
    rng = np.random.default_rng(seed)
    if x_test is None:
        x_test = np.linspace(0, 1, 200)
    f = haqiqiy_funksiya(x_test)
    P = np.empty((R, len(x_test)))  # har qator - bitta modelning bashorati
    for r in range(R):
        x, y = namuna_ol(n_train, rng)
        w = ridge_fit(vandermonde(x, daraja), y, lam)
        P[r] = bashorat(w, x_test, daraja)
    ortacha = P.mean(axis=0)
    bias2 = np.mean((ortacha - f) ** 2)
    variance = np.mean(P.var(axis=0))
    # Test MSE: har bir model uchun yangi shovqinli y bilan
    y_test = f[None, :] + rng.normal(0, SIGMA, P.shape)
    test_mse = np.mean((P - y_test) ** 2)
    return dict(bias2=bias2, variance=variance, shovqin=SIGMA**2,
                yigindi=bias2 + variance + SIGMA**2, test_mse=test_mse, P=P,
                x_test=x_test)
