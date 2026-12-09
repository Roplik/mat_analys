# -*- coding: utf-8 -*-
"""
Компьютерная задача 2: спектральный анализ, ряд Лорана,
устойчивый цифровой фильтр для подавления аномальной гармоники.
Файл положить рядом с variant_19.csv.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "variant_19.csv"
K_MAX = 50
K_APPROX = [2, 20]
R = 0.95              # радиус полюсов, 0.8 < R < 0.99
K_ANOM_MANUAL = None  # например, 10; None — автоопределение

# ---------------------------------------------------------------------
# 1. Загрузка данных
# ---------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
df.columns = [c.strip().lower() for c in df.columns]
t = df["index"].to_numpy(dtype=float)
x = df["traffic"].to_numpy(dtype=float)
N = len(x)
n = np.arange(N)

print(f"N = {N}")
print(f"min = {x.min():.3f}, max = {x.max():.3f}, mean = {x.mean():.3f}")

# ---------------------------------------------------------------------
# 2. Коэффициенты Фурье a_k, b_k, A_k  (k = 0..50)
#    a_k = (2/N) sum x[n] cos(2*pi*k*n/N)
#    b_k = (2/N) sum x[n] sin(2*pi*k*n/N)
#    A_k = sqrt(a_k^2 + b_k^2)
# ---------------------------------------------------------------------
a = np.zeros(K_MAX + 1)
b = np.zeros(K_MAX + 1)

for k in range(K_MAX + 1):
    ang = 2.0 * np.pi * k * n / N
    a[k] = (2.0 / N) * np.sum(x * np.cos(ang))
    b[k] = (2.0 / N) * np.sum(x * np.sin(ang))

A = np.sqrt(a**2 + b**2)

# ---------------------------------------------------------------------
# 3. Комплексные коэффициенты c_k
#    c0 = a0/2
#    c_k = (a_k - i b_k)/2,  k > 0
#    c_{-k} = conj(c_k)
# ---------------------------------------------------------------------
c = np.zeros(K_MAX + 1, dtype=complex)
c[0] = a[0] / 2.0
c[1:] = (a[1:] - 1j * b[1:]) / 2.0

print("\n k        a_k          b_k          A_k        |c_k|       A_k/2")
for k in range(0, 11):
    print(f"{k:2d} {a[k]:12.4f} {b[k]:12.4f} {A[k]:12.4f} "
          f"{abs(c[k]):12.4f} {A[k]/2:12.4f}")

print("\nПроверка связи: для k>0 должно быть |c_k| = A_k/2.")
print("Для k=0: c0 = a0/2 =", c[0].real)

# ---------------------------------------------------------------------
# 4. Поиск аномальной гармоники
# ---------------------------------------------------------------------
k_spec = np.arange(1, K_MAX + 1)
A_spec = A[1:]

thr = A_spec.mean() + 3.0 * A_spec.std()

peaks = []
for i in range(len(A_spec)):
    left = A_spec[i - 1] if i > 0 else -np.inf
    right = A_spec[i + 1] if i < len(A_spec) - 1 else -np.inf
    if A_spec[i] > thr and A_spec[i] >= left and A_spec[i] >= right:
        peaks.append(int(k_spec[i]))

if K_ANOM_MANUAL is not None:
    K_ANOM = int(K_ANOM_MANUAL)
elif peaks:
    K_ANOM = max(peaks, key=lambda kk: A[kk])
else:
    K_ANOM = int(k_spec[np.argmax(A_spec)])

print(f"\nПорог mean+3σ = {thr:.4f}")
print("Пики выше порога, k =", peaks)
print("Выбранная аномальная гармоника K_ANOM =", K_ANOM)
print(f"A_{K_ANOM} = {A[K_ANOM]:.4f}, |c_{K_ANOM}| = {abs(c[K_ANOM]):.4f}")

# ---------------------------------------------------------------------
# 5. Ряд Лорана: первые 5 гармоник
#    T(n) ≈ c0 + sum_{k=1}^5 (c_k z^k + conj(c_k) z^{-k})
#    z = exp(i*2*pi*n/N)
# ---------------------------------------------------------------------
def laurent_partial(c, K, N):
    n = np.arange(N)
    z = np.exp(2j * np.pi * n / N)
    y = np.full(N, c[0].real, dtype=complex)
    for k in range(1, K + 1):
        y += c[k] * (z ** k) + np.conj(c[k]) * (z ** (-k))
    return y.real

y5 = laurent_partial(c, 5, N)

print("\nРяд Лорана (первые 5 гармоник):")
print("T(n) ≈ c0 + Σ_{k=1..5} [ c_k z^k + conj(c_k) z^{-k} ],  z=e^{i2πn/N}")
for k in range(0, 6):
    print(f"  c_{k} = {c[k]:.6f}")

plt.figure(figsize=(12, 5))
plt.plot(t, x, "k", lw=0.9, label="исходный traffic")
plt.plot(t, y5, "r", lw=1.5, label="ряд Лорана, K=5")
plt.title("variant_19: частичная сумма ряда Лорана (5 гармоник)")
plt.xlabel("index")
plt.ylabel("traffic")
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("variant19_laurent_5.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------
# 6. Устойчивый фильтр-пробка
#    z0 = exp(i*2*pi*K_ANOM/N)
#    нули: z0, conj(z0)      — на единичной окружности
#    полюса: p0 = R*z0, conj(p0) — внутри единичного круга
#
#    H(z) = G * ((z-z0)(z-conj(z0))) /
#                ((z-p0)(z-conj(p0)))
#
#    G выбираем так, чтобы H(1)=1.
# ---------------------------------------------------------------------
z0 = np.exp(2j * np.pi * K_ANOM / N)
p0 = R * z0

G = ((1 - p0) * (1 - np.conj(p0))) / ((1 - z0) * (1 - np.conj(z0)))

def H_values(N, z0, p0, G):
    k = np.arange(N)
    z = np.exp(2j * np.pi * k / N)
    num = (z - z0) * (z - np.conj(z0))
    den = (z - p0) * (z - np.conj(p0))
    return G * num / den

H = H_values(N, z0, p0, G)

print("\nПолюса и нули фильтра:")
print(f"  нули:   z0 = {z0:.6f}, conj(z0) = {np.conj(z0):.6f}, |z0| = {abs(z0):.6f}")
print(f"  полюса: p0 = {p0:.6f}, conj(p0) = {np.conj(p0):.6f}, |p0| = {abs(p0):.6f}")
print(f"  R = {R}, поэтому |p0| = {abs(p0):.6f} < 1 — фильтр устойчив.")
print(f"  H(z0) = {H[K_ANOM]:.3e}  (нуль на аномальной частоте)")

# Карта полюсов и нулей
plt.figure(figsize=(6, 6))
theta = np.linspace(0, 2 * np.pi, 500)
plt.plot(np.cos(theta), np.sin(theta), "k--", lw=1, label="|z|=1")
plt.scatter([z0.real, z0.conjugate().real],
            [z0.imag, z0.conjugate().imag],
            marker="o", s=80, facecolors="none", edgecolors="blue",
            label="нули")
plt.scatter([p0.real, p0.conjugate().real],
            [p0.imag, p0.conjugate().imag],
            marker="x", s=90, color="red", label="полюса")
plt.axhline(0, color="gray", lw=0.5)
plt.axvline(0, color="gray", lw=0.5)
plt.gca().set_aspect("equal", adjustable="box")
plt.title(f"Нули и полюса фильтра, K_ANOM={K_ANOM}, R={R}")
plt.xlabel("Re z")
plt.ylabel("Im z")
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("variant19_pz_map.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------
# 7. Фильтрация: Y[k] = H(e^{i2πk/N}) X[k]
#    X[k] = DFT(x)
#    y[n] = IDFT(Y) — берём действительную часть
# ---------------------------------------------------------------------
X = np.fft.fft(x)
Y = H * X
y = np.fft.ifft(Y).real

# Спектр после фильтрации для сравнения
A_y = 2.0 / N * np.abs(Y)
A_y[0] = np.abs(Y[0]) / N

print("\nПосле фильтрации:")
print(f"  A_y[{K_ANOM}] = {A_y[K_ANOM]:.6e}  (должно быть ≈ 0)")
print(f"  max|y-x| = {np.max(np.abs(y - x)):.4f}")

plt.figure(figsize=(12, 5))
plt.plot(t, x, "k", lw=0.9, label="исходный traffic")
plt.plot(t, y, "r", lw=1.2, label=f"после фильтра, K_ANOM={K_ANOM}")
plt.title("variant_19: исходный и очищенный трафик")
plt.xlabel("index")
plt.ylabel("traffic")
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("variant19_filtered_signal.png", dpi=150)
plt.show()

plt.figure(figsize=(12, 4))
plt.stem(np.arange(1, K_MAX + 1), A[1:], basefmt=" ", label="до фильтра")
plt.stem(np.arange(1, K_MAX + 1), A_y[1:K_MAX + 1], basefmt=" ", label="после фильтра")
plt.title(f"Спектр до и после фильтра, подавлена k={K_ANOM}")
plt.xlabel("k")
plt.ylabel("A_k")
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("variant19_spectrum_before_after.png", dpi=150)
plt.show()