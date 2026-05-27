import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy import stats

df = pd.read_excel('сои4.xlsx', sheet_name='Лист1', skiprows=1, nrows=16, usecols=[0,1])
df.columns = ['Year', 'Obesity']
df = df.dropna()

years = df['Year'].values
y = df['Obesity'].values
n = len(y)
y_mean = y.mean()

os.makedirs('outputs', exist_ok=True)

# Рисунок 1
plt.figure(figsize=(10, 6))
plt.bar(years, y, color='steelblue', edgecolor='black')
plt.plot(years, y, color='black', marker='o')
plt.xlabel('Год')
plt.ylabel('Распространенность ожирения (%)')
plt.title('Рисунок 1 – Динамика ожирения в США (2007-2022)')
plt.xticks(years, rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('outputs/fig1.png', dpi=150)
plt.close()

# Сериальные корреляции
def serial_corr(y, k, y_mean):
    num = np.sum((y[k:] - y_mean) * (y[:-k] - y_mean))
    den = np.sum((y - y_mean) ** 2)
    return num / den if den != 0 else 0

lags = [1,2,3,4,5,6]
r_k = [serial_corr(y, k, y_mean) for k in lags]
ci = 1.96 / np.sqrt(n)

print('Таблица 1 – Сериальные корреляции')
print(f'{"Лаг":<5} {"r_k":<10} {"Значимость"}')
for lag, r in zip(lags, r_k):
    sig = 'Да' if abs(r) > ci else 'Нет'
    print(f'{lag:<5} {r:<10.3f} {sig}')

# Коррелограмма
plt.figure(figsize=(8, 5))
plt.stem(lags, r_k, basefmt=' ')
plt.axhline(ci, color='red', linestyle='--', label=f'+{ci:.3f}')
plt.axhline(-ci, color='red', linestyle='--', label=f'-{ci:.3f}')
plt.axhline(0, color='black', linewidth=0.5)
plt.xlabel('Лаг')
plt.ylabel('r_k')
plt.title('Рисунок 2 – Коррелограмма')
plt.xticks(lags)
plt.legend()
plt.grid(axis='y', linestyle=':', alpha=0.5)
plt.tight_layout()
plt.savefig('outputs/fig2_correlogram.png', dpi=150)
plt.close()

# Дарбин-Уотсон
e = y - y_mean
dw = np.sum(np.diff(e)**2) / np.sum(e**2)
print(f'\nДарбин-Уотсон: d = {dw:.4f}')

# Критерий Ирвина
sigma = np.std(y, ddof=1)
lambda_t = np.zeros(n)
lambda_t[1:] = np.abs(np.diff(y)) / sigma
lambda_tabl = 2.18

print(f'\nКритерий Ирвина (σ={sigma:.2f}, λ_табл={lambda_tabl})')
print(f'{"Год":<6} {"λ_t":<8} {"Аномалия"}')
for i in range(n):
    if i == 0:
        print(f'{int(years[i]):<6} {"-":<8} {"-"}')
    else:
        anom = 'Да' if lambda_t[i] > lambda_tabl else 'Нет'
        print(f'{int(years[i]):<6} {lambda_t[i]:<8.3f} {anom}')

# Скользящая средняя
sma = pd.Series(y).rolling(3).mean().values

# Тренд
t = np.arange(1, n+1)
b, a = np.polyfit(t, y, 1)
trend = a + b * t
r2 = 1 - np.sum((y - trend)**2) / np.sum((y - y_mean)**2)

print(f'\nЛинейный тренд: y = {a:.3f} + {b:.3f}*t')
print(f'R² = {r2:.4f}')
print(f'Среднегодовой прирост: {b:.3f} п.п.')

# Проверка тренда (t-критерий)
part1 = y[:8]
part2 = y[8:]
t_stat, p_val = stats.ttest_ind(part1, part2, equal_var=False)
print(f'\nt-критерий: t={t_stat:.2f}, p={p_val:.2e}')
print('Вывод:', 'Тренд значим' if p_val < 0.05 else 'Тренд не значим')

# Рисунок 3
plt.figure(figsize=(11, 6))
plt.plot(years, y, 'o-', label='Факт', markersize=5)
plt.plot(years, sma, 's--', label='Скользящая средняя (m=3)')
plt.plot(years, trend, 'r-', label=f'Тренд: {a:.1f}+{b:.2f}t')
plt.xlabel('Год')
plt.ylabel('Распространенность ожирения (%)')
plt.title('Рисунок 3 – Исходные данные и тренд')
plt.xticks(years, rotation=45)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('outputs/fig3_trend.png', dpi=150)
plt.close()

print('\nГотово. Графики в папке outputs/')