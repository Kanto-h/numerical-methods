import numpy as np
from scipy.integrate import solve_ivp
import math

t0 = 0.0
tk = 0.9
y0 = 0.0
c = 0.545

history_t = [[0.0, 0.01, 0.02],[0.0, 0.05, 0.1],[0.0, 0.1, 0.2]]
dots = [[0.0, 0.01005038, 0.02020305],[0.0, 0.05129891, 0.10540918], [0.0, 0.10540918, 0.22360676]]
h_values = [0.01, 0.05, 0.1]


history_t1 = [0.0, 0.2, 0.4]
dots1 = [0.0, 0.02020305, 0.04082480]
h1 = 0.02

history_t2 = [0.0, 0.2, 0.4, 0.6]
dots2 = [0.0, 0.02020305, 0.04082480, 0.51639775]


diff_brayt = []

def exact_solution(t):
    if t >= 1.0:
        return float('nan')
    return t / math.sqrt(1 - t)


def get_h_max(t, y, c):
    if abs(y) < 1e-12:
        return float('inf')

    lambda_max = -(t * (2 - t)) / (2 * (y ** 2) * ((1 - t) ** 2))

    if lambda_max == 0:
        return float('inf')

    h_max = c / abs(lambda_max)
    return h_max


def f(t, y):
    if abs(y) < 1e-12:
        return 1.0
    return (t / (2 * y)) * ((2 - t) / (1 - t)**2)


def G_func(y, t, h, history_y):
    u0, u1, u2 = history_y

    f_val = (t / (2 * y)) * ((2 - t) / (1 - t) ** 2)

    return y - (18 / 11) * u2 + (9 / 11) * u1 - (2 / 11) * u0 - (6 / 11) * h * f_val


def G_prime(y, t, h):

    df_dy = -(t * (2 - t)) / (2 * (y ** 2) * ((1 - t) ** 2))

    return 1.0 - (6 / 11) * h * df_dy


def f_scipy(t, y):
    return [f(t, y[0])]

h = h_values[0]

t_eval = np.arange(t0, tk + 1e-9, h)

solution = solve_ivp(f_scipy, [t0, tk], [y0], t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-8)

print(f"Еталонний розв'язок (scipy), крок h = {h}:")
print(f"{'Крок (n)':<10} | {'t':<10} | {'Значення (y)':<20}")
print("-" * 45)

for i in range(len(t_eval)):
    print(f"{i:<10} | {solution.t[i]:<10.4f} | {solution.y[0][i]:<20.8f}")


def explicit_step(history_t, y, h, history_f):
    y_next = 10 * y[0] + 9 * y[1] - 18 * y[2] + 3 * h * (history_f[0] + 6 * history_f[1] + 3 * history_f[2])
    t_new = history_t [-1] + h
    f_final = f(t_new, y_next)
    return y_next, f_final, t_new


def explicit_solve(y, h, history_t):
    print(f"\nРозв'язок явним методом, крок h = {h}:")
    print(f"{'t':<8} | {'y (Метод)':<15} | {'y (Точне)':<15} | {'Похибка':<15} | {'h_max (теор.)':<15}")
    print("-" * 75)

    history_f = [f(t, val) for t, val in zip(history_t, y)]

    for t_val, y_val in zip(history_t, y):
        y_exact = exact_solution(t_val)
        error = abs(y_val - y_exact)
        h_max_curr = get_h_max(t_val, y_val, c)
        print(f"{t_val:<8.4f} | {y_val:<15.6e} | {y_exact:<15.6e} | {error:<15.6e} | {h_max_curr:<15.6f}")

    while history_t[-1] + h <= tk + 1e-5:
        y_next, f_final, t_next = explicit_step(history_t, y, h, history_f)

        history_t.append(t_next)
        history_t.pop(0)

        history_f.append(f_final)
        history_f.pop(0)
        y.append(y_next)
        y.pop(0)

        y_exact = exact_solution(t_next)
        error = abs(y_next - y_exact)
        h_max_val = get_h_max(t_next, y_next, c)

        print(f"{t_next:<8.4f} | {y_next:<15.6e} | {y_exact:<15.6e} | {error:<15.6e} | {h_max_val:<15.6e}")

for h1, t_list, y_list in zip(h_values, history_t, dots):
    explicit_solve(y_list.copy(), h, t_list.copy())


curr_t_list = list(history_t1)
curr_y_list = [exact_solution(t) for t in curr_t_list]

results_t = list(curr_t_list)
results_y = list(curr_y_list)


def gir_step(history_t, history_y, h):
    eps = 1e-7
    t_next = history_t[-1] + h
    y_curr = history_y[-1]
    max_iter = 100

    for i in range(max_iter):
        g_val = G_func(y_curr, t_next, h, history_y)
        g_prime_val = G_prime(y_curr, t_next, h)

        y_new = y_curr - (g_val / g_prime_val)

        if abs(y_new - y_curr) < eps:
            return y_new

        y_curr = y_new

curr_y_list = [exact_solution(t) for t in history_t1]

while curr_t_list[-1] < tk - 1e-9:
    y_next = gir_step(curr_t_list, curr_y_list, h)
    t_next = curr_t_list[-1] + h

    results_t.append(t_next)
    results_y.append(y_next)

    curr_t_list = [curr_t_list[1], curr_t_list[2], t_next]
    curr_y_list = [curr_y_list[1], curr_y_list[2], y_next]

print(f"\nРезультати методу Гіра (m=3), крок h = {h}:")
print(f"{'t':<10} | {'Метод Гіра':<20} | {'Точне значення':<20}")
print("-" * 55)
for i in range(len(results_t)):
    exact = exact_solution(results_t[i])
    print(f"{results_t[i]:<10.4f} | {results_y[i]:<20.8f} | {exact:<20.8f}")


def G_func_m4(y, t, h, history_y):
    u0, u1, u2, u3 = history_y

    f_val = (t / (2 * y)) * ((2 - t) / (1 - t) ** 2)

    return y - (48 / 25) * u3 + (36 / 25) * u2 - (16 / 25) * u1 + (3 / 25) * u0 - (12 / 25) * h * f_val


def G_prime_m4(y, t, h):
    df_dy = -(t * (2 - t)) / (2 * (y ** 2) * ((1 - t) ** 2))

    return 1.0 - (12 / 25) * h * df_dy


def gir_step_m4(history_t, history_y, h):
    eps = 1e-7
    t_next = history_t[-1] + h
    y_curr = history_y[-1]
    max_iter = 100

    for i in range(max_iter):
        g_val = G_func_m4(y_curr, t_next, h, history_y)
        g_prime_val = G_prime_m4(y_curr, t_next, h)

        y_new = y_curr - (g_val / g_prime_val)

        if abs(y_new - y_curr) < eps:
            return y_new

        y_curr = y_new
    return y_curr


h4 = 0.02

curr_t_list_m4 = list(history_t2)
curr_y_list_m4 = [exact_solution(t) for t in curr_t_list_m4]

results_t_m4 = list(curr_t_list_m4)
results_y_m4 = list(curr_y_list_m4)

while curr_t_list_m4[-1] < tk - 1e-9:
    y_next = gir_step_m4(curr_t_list_m4, curr_y_list_m4, h4)
    t_next = curr_t_list_m4[-1] + h4

    results_t_m4.append(t_next)
    results_y_m4.append(y_next)

    curr_t_list_m4 = [curr_t_list_m4[1], curr_t_list_m4[2], curr_t_list_m4[3], t_next]
    curr_y_list_m4 = [curr_y_list_m4[1], curr_y_list_m4[2], curr_y_list_m4[3], y_next]

print(f"\nРезультати методу Гіра (m=4), крок h = {h4}:")
print(f"{'t':<10} | {'Метод Гіра':<20} | {'Точне значення':<20} | {'Похибка':<15}")
print("-" * 75)
for i in range(len(results_t_m4)):
    exact = exact_solution(results_t_m4[i])
    error = abs(results_y_m4[i] - exact)
    print(f"{results_t_m4[i]:<10.4f} | {results_y_m4[i]:<20.8f} | {exact:<20.8f} | {error:<15.6e}")

import numpy as np
import math


def exact_solution(t):
    if t >= 1.0:
        return float('nan')
    return t / math.sqrt(1 - t)


def f(t, y):
    if abs(y) < 1e-12:
        return 1.0
    return (t / (2 * y)) * ((2 - t) / (1 - t) ** 2)


def df_dy(t, y):
    if abs(y) < 1e-12:
        return 0.0
    return -(t * (2 - t)) / (2 * (y ** 2) * ((1 - t) ** 2))


def get_bdf_coeffs(history_t, t_next):
    t_points = np.append(history_t, t_next)
    k = len(history_t)

    A = np.zeros((k + 1, k + 1))
    for p in range(k + 1):
        for j in range(k + 1):
            A[p, j] = (t_points[j] - t_next) ** p

    b = np.zeros(k + 1)

    coeffs = np.linalg.solve(A, b)
    return coeffs[:-1], coeffs[-1]


def brayton_step(history_t, history_y, t_next):
    eps = 1e-7
    max_iter = 100

    a_hist, a_0 = get_bdf_coeffs(history_t, t_next)
    h_approx = t_next - history_t[-1]
    y_curr = history_y[-1] + h_approx * f(history_t[-1], history_y[-1])

    for _ in range(max_iter):
        f_val = f(t_next, y_curr)

        hist_sum = np.sum(a_hist * history_y)
        g_val = a_0 * y_curr + hist_sum - f_val

        # G'(y) = a_0 - df/dy
        g_prime_val = a_0 - df_dy(t_next, y_curr)

        y_new = y_curr - (g_val / g_prime_val)

        if abs(y_new - y_curr) < eps:
            return y_new

        y_curr = y_new

    return y_curr


curr_t_list = [0.0, 0.05, 0.1]
curr_y_list = [exact_solution(t) for t in curr_t_list]

future_t_points = [0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.7, 0.85]

print("Результат метода Брайтона (BDF) с переменнім кроком:")
print(f"{'t':<10} | {'Крок h':<10} | {'Метод Брайтона':<18} | {'Точне значення':<18} | {'Похибка':<15}")
print("-" * 80)

for i in range(len(curr_t_list)):
    t = curr_t_list[i]
    y = curr_y_list[i]
    exact = exact_solution(t)
    print(f"{t:<10.4f} | {'START':<10} | {y:<18.8f} | {exact:<18.8f} | {abs(y - exact):<15.6e}")

for t_next in future_t_points:
    current_h = t_next - curr_t_list[-1]

    y_next = brayton_step(curr_t_list, curr_y_list, t_next)

    curr_t_list = [curr_t_list[1], curr_t_list[2], t_next]
    curr_y_list = [curr_y_list[1], curr_y_list[2], y_next]

    exact = exact_solution(t_next)
    error = abs(y_next - exact)

    print(f"{t_next:<10.4f} | {current_h:<10.4f} | {y_next:<18.8f} | {exact:<18.8f} | {error:<15.6e}")