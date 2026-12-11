# -*- coding: utf-8 -*-
"""
Спектральный анализ трафика variant_15.csv
ДПФ считается вручную по формулам из методички (без FFT и сложных функций).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "variant_15.csv"
K_MAX = 50
K_APPROX = [2, 20]

# ---------------------------------------------------------------------
# Шаг 1. Загрузка данных
# ---------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
df.columns = [c.strip().lower() for c in df.columns]
t = df["index"].to_numpy(dtype=float)
x = df["traffic"].to_numpy(dtype=float)
N = len(x)
j = np.arange(N)

print(f"Загружено N = {N} точек")
print(f"min traffic = {np.min(x):.3f}, max = {np.max(x):.3f}")

plt.figure(figsize=(12, 4))
plt.plot(t, x, lw=0.9, color="black")
plt.title("variant_15: исходный трафик от времени (index)")
plt.xlabel("index")
plt.ylabel("traffic, пакетов/с")
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("variant15_step1_signal.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------
# Шаг 2. Коэффициенты Фурье вручную по формулам ДПФ
# a_k = (2/N) * sum(x_j * cos(2*pi*k*j/N))
# b_k = (2/N) * sum(x_j * sin(2*pi*k*j/N))
# A_k = sqrt(a_k^2 + b_k^2)
# ---------------------------------------------------------------------
a = np.zeros(K_MAX + 1)
b = np.zeros(K_MAX + 1)

for k in range(K_MAX + 1):
    ang = 2.0 * np.pi * k * j / N
    a[k] = (2.0 / N) * np.sum(x * np.cos(ang))
    b[k] = (2.0 / N) * np.sum(x * np.sin(ang))

A = np.sqrt(a**2 + b**2)
mean_level = a[0] / 2.0

print(f"\na0/2 (постоянная составляющая / средний уровень) = {mean_level:.4f}")
print(f"{'k':>3} {'a_k':>12} {'b_k':>12} {'A_k':>12}")
for k in range(0, 25):
    print(f"{k:>3} {a[k]:>12.4f} {b[k]:>12.4f} {A[k]:>12.4f}")

# ---------------------------------------------------------------------
# Шаг 3. Построение амплитудного спектра A_k
# ---------------------------------------------------------------------
plt.figure(figsize=(12, 4))
plt.stem(np.arange(1, K_MAX + 1), A[1:], basefmt=" ")
plt.title("variant_15: амплитудный спектр A_k, k = 1..50")
plt.xlabel("k — номер гармоники")
plt.ylabel("A_k")
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("variant15_step3_spectrum.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------
# Шаг 4. Поиск аномальных частот по амплитудному спектру (без std и сигм)
# ---------------------------------------------------------------------
# Выбираем гармоники, амплитуда которых резко выделяется на фоне остальных (например, A_k > 15)
porog = 15.0
peaks = []
for k in range(1, K_MAX + 1):
    if A[k] > porog:
        peaks.append(k)

print(f"\nАномальные гармоники с амплитудой A_k > {porog}: k = {peaks}")

print("\nТоп-10 гармоник по величине амплитуды A_k:")
top10 = sorted(range(1, K_MAX + 1), key=lambda kk: -A[kk])[:10]
for k in top10:
    print(f"  k = {k:>2}  A_k = {A[k]:10.4f}")

# ---------------------------------------------------------------------
# Шаг 5. Восстановление сигнала тригонометрическим многочленом
# ---------------------------------------------------------------------
def reconstruct(a, b, K, N):
    jj = np.arange(N)
    y = np.full(N, a[0] / 2.0)
    for k in range(1, K + 1):
        y += a[k] * np.cos(2.0 * np.pi * k * jj / N) + b[k] * np.sin(2.0 * np.pi * k * jj / N)
    return y

plt.figure(figsize=(12, 5))
plt.plot(t, x, label="исходный ряд", color="black", lw=0.9, alpha=0.7)

for K in K_APPROX:
    xK = reconstruct(a, b, K, N)
    # Обычная средняя абсолютная ошибка приближения (без статистических функций)
    mae = np.sum(np.abs(x - xK)) / N
    plt.plot(t, xK, lw=1.5, label=f"K={K}, средняя ошибка={mae:.2f}")
    print(f"K = {K:>2}: средняя ошибка приближения = {mae:.4f}")

plt.title("variant_15: приближение тригонометрическим многочленом")
plt.xlabel("index")
plt.ylabel("traffic")
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("variant15_step5_approx.png", dpi=150)
plt.show()
