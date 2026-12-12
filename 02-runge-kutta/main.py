import math
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import  numpy as np

def f(t, y):
    if t == 0 and y == 0:
        return math.sqrt(2)
    if y == 0:
        return 1e10
    return (t / y) * ((2 - t) / (1 - t) ** 2)


def solution(t):
    if t >= 1: return float('nan')
    return t * math.sqrt(2 / (1 - t))


def get_h_max(t, y_exact):
    if y_exact == 0:
        return math.sqrt(2)
    lam = (t * (2-t))/(y_exact ** 2 * (1-t) ** 2)
    h_max = 2.5 / abs(lam)
    return h_max


def rk4_step(t, y, h):
    k1 = f(t, y)
    k2 = f(t + h / 2, y + h / 2 * k1)
    k3 = f(t + h / 2, y + h / 2 * k2)
    k4 = f(t + h, y + h * k3)

    y_next = y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return y_next


def solve_rk4(h, t0=0.0, y0=0.0, tk=0.9):
    print(f"\n Розрахунок для кроку h = {h}")
    t = t0
    y = y0

    print(f"{'t':<10} | {'y (РК4)':<15} | {'y (Точне)':<15} | {'Похибка':<15} | {'Макс. крок':<15}")
    print("-" * 80)

    start_h_max = get_h_max(t, solution(t))
    print(f"{t:<10.2f} | {y:<15.6f} | {solution(t):<15.6f} | {0.0:<15.6f} | {start_h_max:<15.6f}")

    while t < tk - 1e-9:
        try:
            y = rk4_step(t, y, h)
            t = t + h

            y_exact = solution(t)
            error = abs(y - y_exact)

            current_h_max = get_h_max(t, y_exact)

            print(f"{t:<10.2f} | {y:<15.6f} | {y_exact:<15.6f} | {error:<15.6f} | {current_h_max:<15.6f}")

        except Exception as e:
            print(f"Рішення РОЗБІГЛОСЯ! Помилка на кроці t = {t:.2f}: {e}")
            break


steps_to_test = [0.3, 0.25, 0.35, 0.2]

for h in steps_to_test:
    solve_rk4(h)


def implicit_rk4_step(t, y, h):
    t_next = t + h

    def equation(Y):
        Y_float = Y[0]

        if Y_float < 1e-7:
            Y_float = 1e-7

        k1 = f(t_next, Y_float)
        k2 = f(t_next - h / 2, Y_float - (h / 2) * k1)
        k3 = f(t_next - h / 2, Y_float - (h / 2) * k2)
        k4 = f(t_next - h, Y_float - h * k3)

        return Y_float - y - (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    Y_guess = y + h * f(t, y)

    Y_next = fsolve(equation, [Y_guess])[0]
    return Y_next


def solve_implicit_rk4(h, t0=0.001, tk=0.9):
    print(f"\n--- НЕЯВНИЙ метод РК4: Розрахунок для кроку h = {h} ---")

    t = t0
    y = solution(t0)

    print(f"{'t':<10} | {'y (Неявний)':<15} | {'y (Точне)':<15} | {'Похибка':<15}")
    print("-" * 65)
    print(f"{t:<10.2f} | {y:<15.6f} | {solution(t):<15.6f} | {0.0:<15.6f}")

    while t < tk - 1e-9:
        try:
            y = implicit_rk4_step(t, y, h)
            t = t + h

            y_exact = solution(t)
            error = abs(y - y_exact)

            print(f"{t:<10.2f} | {y:<15.6f} | {y_exact:<15.6f} | {error:<15.6f}")

        except Exception as e:
            print(f"Рішення РОЗБІГЛОСЯ! Помилка на кроці t = {t:.2f}: {e}")
            break


steps_to_test = [0.35, 0.4, 0.3]

for h in steps_to_test:
    solve_implicit_rk4(h)


def rkf45_step(t, y, h):
    # Коф Фельберга (k1 ... k6)
    k1 = f(t, y)
    k2 = f(t + 1 / 4 * h, y + h * (1 / 4 * k1))
    k3 = f(t + 3 / 8 * h, y + h * (3 / 32 * k1 + 9 / 32 * k2))
    k4 = f(t + 12 / 13 * h, y + h * (1932 / 2197 * k1 - 7200 / 2197 * k2 + 7296 / 2197 * k3))
    k5 = f(t + h, y + h * (439 / 216 * k1 - 8 * k2 + 3680 / 513 * k3 - 845 / 4104 * k4))
    k6 = f(t + 1 / 2 * h, y + h * (-8 / 27 * k1 + 2 * k2 - 3544 / 2565 * k3 + 1859 / 4104 * k4 - 11 / 40 * k5))

    y4 = y + h * (25 / 216 * k1 + 1408 / 2565 * k3 + 2197 / 4104 * k4 - 1 / 5 * k5)

    y5 = y + h * (16 / 135 * k1 + 6656 / 12825 * k3 + 28561 / 56430 * k4 - 9 / 50 * k5 + 2 / 55 * k6)

    return y4, y5


def solve_embedded_rk(h_start, tol=1e-5, t0=0.001, tk=0.9):
    print(f"\n--- ВКЛАДЕНИЙ метод (РК-Фельберг 4/5). Початковий крок h = {h_start} ---")

    t = t0
    y = solution(t0)
    h = h_start

    print(f"{'t':<10} | {'y (RKF45)':<15} | {'y (Точне)':<15} | {'Поточний крок h':<15}")
    print("-" * 65)
    print(f"{t:<10.2f} | {y:<15.6f} | {solution(t):<15.6f} | {h:<15.6f}")

    while t < tk - 1e-9:
        if t + h > tk:
            h = tk - t

        try:
            y4, y5 = rkf45_step(t, y, h)

            error = abs(y5 - y4)

            error = max(error, 1e-15)

            if error <= tol:
                t = t + h
                y = y5
                print(f"{t:<10.2f} | {y:<15.6f} | {solution(t):<15.6f} | {h:<15.6f}")

            h_new = h * 0.9 * (tol / error) ** 0.2

            h = max(1e-5, min(h_new, 5 * h))

        except Exception as e:
            print(f"Помилка в обчисленнях на t = {t:.4f}: {e}")
            break

solve_embedded_rk(h_start=0.4)


def f_scipy(t, y):
    y_val = y[0]
    if y_val == 0:
        return [1e10]

    dydt = (t / y_val) * ((2 - t) / (1 - t) ** 2)
    return [dydt]


def solve_builtin():
    print("\n--- Завдання 5: Використання стандартної функції solve_ivp (Метод RK45) ---")

    t0 = 0.001
    tk = 0.9
    y0 = [solution(t0)]

    sol = solve_ivp(f_scipy, [t0, tk], y0, method='RK45', rtol=1e-5, atol=1e-5)

    print(f"{'t':<10} | {'y (solve_ivp)':<15} | {'y (Точне)':<15} | {'Похибка':<15}")
    print("-" * 65)

    for i in range(len(sol.t)):
        t_val = sol.t[i]
        y_val = sol.y[0][i]
        y_exact = solution(t_val)
        error = abs(y_val - y_exact)

        print(f"{t_val:<10.4f} | {y_val:<15.6f} | {y_exact:<15.6f} | {error:<15.2e}")

    print(f"\n[Статистика solve_ivp]")
    print(f"Кількість розрахованих точок: {len(sol.t)}")
    print(f"Кількість викликів функції f(t,y): {sol.nfev} разів")


solve_builtin()

def gr(tk, t0, y0):
    t_exact = np.linspace(0, 0.99, 500)
    y_exact = [solution(t) for t in t_exact]

    plt.figure(figsize=(10, 6))

    sol = solve_ivp(f_scipy, [t0, tk], y0, method='Radau', rtol=1e-5, atol=1e-5)
    plt.plot(t_exact, y_exact, 'b-', label='Точне (аналітичне) рішення', linewidth=2)

    plt.plot(sol.t, sol.y[0], 'ro--', label='Вбудований неявний метод РК (Radau)', markersize=5)

    plt.title('Завдання 6: Розв\'язання стандартним неявним методом Рунге-Кутти', fontsize=14)
    plt.xlabel('Час (t)', fontsize=12)
    plt.ylabel('Значення (y)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)

    plt.axvline(x=1.0, color='black', linestyle='-.', alpha=0.5, label='Асимптота t=1')

    plt.ylim(0, 10)
    plt.xlim(0, 1.05)
    plt.show()

    print(f"\n[Статистика вбудованого неявного методу]")
    print(f"Кількість розрахованих точок (кроків): {len(sol.t)}")
    print(f"Кількість викликів функції: {sol.nfev} разів")

t0_start = 0.001
tk_end = 0.95
y0_start = [solution(t0_start)]

gr(tk_end, t0_start, y0_start)