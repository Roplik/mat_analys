# -*- coding: utf-8 -*-
"""
Компьютерная задача: «Спектральный анализ и ряды Лорана в задачах кибербезопасности»
Выполнено строго по методичке.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = "variant_15.csv"
K_MAX = 50

# =====================================================================
# Подготовка: загрузка данных и коэффициенты Фурье из предыдущей работы
# =====================================================================
df = pd.read_csv(CSV_PATH)
df.columns = [c.strip().lower() for c in df.columns]
t = df["index"].to_numpy(dtype=float)
x = df["traffic"].to_numpy(dtype=float)
N = len(x)
n = np.arange(N)

a = np.zeros(K_MAX + 1)
b = np.zeros(K_MAX + 1)

for k in range(K_MAX + 1):
    ang = 2.0 * np.pi * k * n / N
    a[k] = (2.0 / N) * np.sum(x * np.cos(ang))
    b[k] = (2.0 / N) * np.sum(x * np.sin(ang))

A = np.sqrt(a**2 + b**2)

# =====================================================================
# ЧАСТЬ 1. Ряды Лорана
# =====================================================================

# Задание 1. Вычисляем комплексные коэффициенты c_k для k = 0, 1, ..., 50
# c_0 = a_0 / 2; для k > 0: c_k = (a_k - i*b_k) / 2; для k < 0: c_k = (a_k + i*b_k) / 2
c_pos = np.zeros(K_MAX + 1, dtype=complex)  # k = 0..50
c_neg = np.zeros(K_MAX + 1, dtype=complex)  # k = -1..-50 (индекс k соответствует -k)

c_pos[0] = a[0] / 2.0
for k in range(1, K_MAX + 1):
    c_pos[k] = (a[k] - 1j * b[k]) / 2.0
    c_neg[k] = (a[k] + 1j * b[k]) / 2.0

# Задание 2. Модуль |c_k| и сравнение с A_k
print("=== Задание 1-2: Коэффициенты c_k и сравнение |c_k| с A_k ===")
print(f"{'k':>3} {'c_k':>24} {'|c_k|':>12} {'A_k':>12} {'A_k / |c_k|':>12}")
for k in range(0, 11):
    mod_c = np.abs(c_pos[k])
    ratio = A[k] / mod_c if mod_c != 0 else 0
    print(f"{k:>3} {c_pos[k]:>24.4f} {mod_c:>12.4f} {A[k]:>12.4f} {ratio:>12.2f}")

# Задание 3. Запись ряда Лорана для первых 5 гармоник (K = 5)
print("\n=== Задание 3: Ряд Лорана (первые 5 гармоник) ===")
terms = [f"({c_pos[0].real:.2f})"]
for k in range(1, 6):
    terms.append(f"({c_pos[k].real:.2f}{c_pos[k].imag:+.2f}j)*z^{k}")
    terms.append(f"({c_neg[k].real:.2f}{c_neg[k].imag:+.2f}j)*z^-{k}")
print("T(z) ≈ " + " + ".join(terms))

# =====================================================================
# ЧАСТЬ 2. Идея фильтрации с помощью ряда Лорана
# =====================================================================

# Задание 0. Основная аномальная частота из предыдущей работы
# Выбросы каждые 25 отсчетов при N = 500 -> k_anom = 500 / 25 = 20
k_anom = 20
r = 0.99

# Задание 1 и 2. Нули на единичной окружности и полюса внутри круга
z0 = np.exp(1j * 2.0 * np.pi * k_anom / N)
z0_conj = np.conj(z0)
p0 = z0 * r
p0_conj = np.conj(p0)

P_coeffs = [1.0, -2.0 * z0.real, np.abs(z0)**2]
Q_coeffs = [1.0, -2.0 * p0.real, np.abs(p0)**2]

print(f"\n=== Часть 2: Проектирование фильтра для k_anom = {k_anom} ===")
print(f"Нули:   z0 = {z0:.4f}, z0* = {z0_conj:.4f}")
print(f"Полюса: p0 = {p0:.4f}, p0* = {p0_conj:.4f}")
print(f"H(z) = (z^2 {P_coeffs[1]:+.4f}z + {P_coeffs[2]:.4f}) / (z^2 {Q_coeffs[1]:+.4f}z + {Q_coeffs[2]:.4f})")

# Задание 3. Проверка устойчивости и график на комплексной плоскости
print(f"Модули полюсов: |p0| = {np.abs(p0):.4f} < 1, |p0*| = {np.abs(p0_conj):.4f} < 1 -> Фильтр устойчив.")

theta = np.linspace(0, 2 * np.pi, 400)
plt.figure(figsize=(6, 6))
plt.plot(np.cos(theta), np.sin(theta), 'k--', label='Единичная окружность |z|=1')
plt.scatter([z0.real, z0_conj.real], [z0.imag, z0_conj.imag],
            marker='o', s=80, facecolors='none', edgecolors='blue', linewidths=2, label='Нули (z0, z0*)')
plt.scatter([p0.real, p0_conj.real], [p0.imag, p0_conj.imag],
            marker='x', s=80, color='red', linewidths=2, label='Полюса (p0, p0*)')
plt.axhline(0, color='gray', lw=0.5)
plt.axvline(0, color='gray', lw=0.5)
plt.title(f"Нули и полюса фильтра на комплексной плоскости (k={k_anom})")
plt.xlabel("Re(z)")
plt.ylabel("Im(z)")
plt.axis('equal')
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("task2_poles_zeros.png", dpi=150)
plt.show()

# =====================================================================
# ЧАСТЬ 3. Дополнительная часть (наложение фильтра)
# =====================================================================

# Острый импульс раз в 25 отсчетов содержит гармоники k = 20, 40, 60, ..., 240.
anom_harmonics = list(range(20, 250, 20))

def H_raw(z):
    res = 1.0 + 0.0j
    for ka in anom_harmonics:
        zk = np.exp(1j * 2.0 * np.pi * ka / N)
        pk = zk * r
        num = (z - zk) * (z - np.conj(zk))
        den = (z - pk) * (z - np.conj(pk))
        res *= num / den
    return res

# Делим на H_raw(1), чтобы коэффициент передачи на нулевой частоте был равен 1 (уровень 500 не смещался)
H_dc = H_raw(1.0 + 0.0j)

def H_filter(z):
    return H_raw(z) / H_dc

# Шаг 1 и 2. Вычисляем X[z], H(z) и Y[z] = H(z)*X[z] для всех частот k = 0..N-1
X_z = np.zeros(N, dtype=complex)
H_z = np.zeros(N, dtype=complex)
Y_z = np.zeros(N, dtype=complex)

for k in range(N):
    z = np.exp(1j * 2.0 * np.pi * k / N)
    X_z[k] = np.sum(x * (z ** (-n)))
    H_z[k] = H_filter(z)
    Y_z[k] = H_z[k] * X_z[k]

# Шаг 3. Обратное преобразование Фурье для получения очищенного сигнала y[n]
y_filtered = np.zeros(N)
for idx in range(N):
    exp_pos = np.exp(1j * 2.0 * np.pi * np.arange(N) * idx / N)
    y_val = (1.0 / N) * np.sum(Y_z * exp_pos)
    y_filtered[idx] = np.real(y_val)

# Шаг 4. Строим график очищенного сигнала вместе с исходным
plt.figure(figsize=(12, 5))
plt.plot(t, x, label="Исходный трафик x[n]", color="black", alpha=0.5, lw=1.0)
plt.plot(t, y_filtered, label="Очищенный трафик y[n] (после фильтра)", color="red", lw=1.5)
plt.title("Сравнение исходного и отфильтрованного трафика")
plt.xlabel("index (n)")
plt.ylabel("traffic")
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("task2_filtered_signal.png", dpi=150)
plt.show()
