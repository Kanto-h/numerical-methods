import math
from scipy.integrate import solve_ivp
import numpy as np

dots = [[0, 0.149071, 0.316228, 0.507093], [0, 0.316228, 0.730297, 1.341641], [0, 0.408248, 1.000000, 2.121320]]
history_t = [[0, 0.1, 0.2, 0.3], [0, 0.2, 0.4, 0.6], [0, 0.25, 0.5, 0.75]]
hq = [0.1, 0.2, 0.25]

dots1 = [0, 0.149071, 0.316228]
history_t1 = [0, 0.1, 0.2]

y_pc_val = {}
y_ad_val = {}
y_lib_val = {}


def f(t, y):
    if t == 0 and y == 0:
        return math.sqrt(2)
    if y == 0:
        return 1e10
    return (t / y) * ((2 - t) / (1 - t) ** 2)


history_f1 = [f(t, y) for t, y in zip(history_t1, dots1)]


def get_h_max_adam3(t, y_exact):
    if y_exact == 0:
        return math.sqrt(2)
    lam = (t * (2 - t)) / (y_exact ** 2 * (1 - t) ** 2)
    if lam == 0: return math.sqrt(2)
    return 0.545 / abs(lam)


def get_h_max(t, y_exact):
    if y_exact == 0:
        return math.sqrt(2)
    lam = (t * (2 - t)) / (y_exact ** 2 * (1 - t) ** 2)
    h_max = 2 / abs(lam)
    return h_max


def solution(t):
    if t >= 1: return float('nan')
    return t * math.sqrt(2 / (1 - t))


def pc_step(history_f, history_t, y, h):
    y_prog = y + (h / 24) * (55 * history_f[-1] - 59 * history_f[-2] + 37 * history_f[-3] - 9 * history_f[-4])
    t_next = history_t[-1] + h
    f_prog = f(t_next, y_prog)
    y_next = y + (h / 24) * (history_f[-3] - 5 * history_f[-2] + 19 * history_f[-1] + 9 * f_prog)
    f_final = f(t_next, y_next)
    history_f.append(f_final)
    history_f.pop(0)
    return y_next, history_f, t_next

def solve_pc(history_f, history_t, y, h):
    t_curr = history_t[-1]
    print(f"\n Розв’язок методом Прогноз-Корекція (h={h})")
    print(f"{'t':<10} | {'y (PC)':<15} | {'y (Точне)':<15} | {'Похибка':<15} | {'Макс. крок':<15}")
    print("-" * 80)
    while t_curr < 0.9 - 1e-9:
        try:
            y_next, history_f, t_next = pc_step(history_f, history_t, y, h)
            history_t.append(t_next)
            history_t.pop(0)
            t_curr = t_next
            y = y_next
            y_curr = solution(t_curr)
            error = abs(y - y_curr)
            current_h_max = get_h_max(t_curr, y_curr)
            if h == 0.1:
                y_pc_val[round(t_curr, 2)] = y
            print(f"{t_curr:<10.2f} | {y:<15.6f} | {y_curr:<15.6f} | {error:<15.6f} | {current_h_max:<15.6f}")
        except Exception as e:
            print(f"Рішення РОЗБІГЛОСЯ! Помилка на кроці t = {t_curr:.2f}: {e}")
            break

for h, t_list, y_list in zip(hq, history_t, dots):
    hist_f = [f(t, y) for t, y in zip(t_list, y_list)]  
    y_start = y_list[-1]
    solve_pc(hist_f, t_list.copy(), y_start, h)


def adam_step(history_f, history_t, y, h):
    y_next = y + (h / 24) * (55 * history_f[-1] - 59 * history_f[-2] + 37 * history_f[-3] - 9 * history_f[-4])
    t_new = history_t[-1] + h
    f_final = f(t_new, y_next)
    history_f.append(f_final)
    history_f.pop(0)
    return y_next, history_f, t_new


def solve_adam(history_f, history_t, y, h):
    t_curr = history_t[-1]

    print(f"\n Розв’язок методом 4 порядку (h={h})")
    print(f"{'t':<10} | {'y (Adam)':<15} | {'y (Точне)':<15} | {'Похибка':<15}")
    print("-" * 70)

    while t_curr < 0.9 - 1e-9:
        try:
            y_next, history_f, t_next = adam_step(history_f, history_t, y, h)

            history_t.append(t_next)
            history_t.pop(0)

            t_curr = t_next
            y = y_next

            y_curr = solution(t_curr)
            error = abs(y - y_curr)

            if h == 0.1:
                y_ad_val[round(t_curr, 2)] = y

            print(f"{t_curr:<10.2f} | {y:<15.6f} | {y_curr:<15.6f} | {error:<15.6f}")

        except Exception as e:
            print(f"Помилка: {e}")
            break


for h, t_list, y_list in zip(hq, history_t, dots):
    history_f = [f(t, y) for t, y in zip(t_list, y_list)]
    y_start = y_list[-1]
    solve_adam(history_f, t_list.copy(), y_start, h)


def adam_step_3(history_f1, history_t1, y, h):
    y_next = y + (h / 12) * (23 * history_f1[-1] - 16 * history_f1[-2] + 5 * history_f1[-3])
    t_new = history_t1[-1] + h
    f_final = f(t_new, y_next)
    history_f1.append(f_final)
    history_f1.pop(0)
    return y_next, history_f1, t_new


def solve_adam_3(history_f1, history_t1, y, h):
    t_curr = history_t1[-1]

    print(f"\n Розв’язок методом 3 порядку (h={h})")
    print(f"{'t':<10} | {'y (Adam)':<15} | {'y (Точне)':<15} | {'Похибка':<15} | {'h_max (Теор)':<15} | {'Статус'}")
    print("-" * 95)

    while t_curr < 0.9 - 1e-9:
        try:
            y_next, history_f1, t_next = adam_step_3(history_f1, history_t1, y, h)

            history_t1.append(t_next)
            history_t1.pop(0)

            t_curr = t_next
            y = y_next

            y_curr = solution(t_curr)
            error = abs(y - y_curr)

            current_h_max = get_h_max_adam3(t_curr, y_curr)

            status = "OK" if h <= current_h_max else "НЕСТІЙКО"

            print(
                f"{t_curr:<10.2f} | {y:<15.6f} | {y_curr:<15.6f} | {error:<15.6f} | {current_h_max:<15.6f} | {status}")

        except Exception as e:
            print(f"Помилка: {e}")
            break


y_start_3 = dots1[-1]
h_test = 0.6

solve_adam_3(history_f1, history_t1.copy(), y_start_3, h_test)


def f_ivp(t, y):
    if t == 0: return math.sqrt(2)
    return (t / y[0]) * ((2 - t) / (1 - t) ** 2)


t_points = np.arange(0.1, 1.0, 0.1)
sol_lib = solve_ivp(f_ivp, [0, 0.9], [0], method='LSODA', t_eval=t_points)

print(f"\n{'t':<10} | {'y (Library)':<15} | {'y (Точне)':<15} | {'Похибка':<15}")
print("-" * 70)

for t_val, y_val in zip(sol_lib.t, sol_lib.y[0]):
    y_true = solution(t_val)
    error = abs(y_val - y_true)

    y_lib_val[round(t_val, 2)] = y_val

    print(f"{t_val:<10.2f} | {y_val:<15.6f} | {y_true:<15.6f} | {error:<15.6f}")

print("\n" + "=" * 60)
print(f"{'t':<5} | {'Err PC (п.1)':<15} | {'Err Adam4 (п.3)':<15} | {'Err Lib (п.5)':<15}")
print("-" * 60)

t_steps_final = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

for t in t_steps_final:
    y_true = solution(t)

    val_pc = y_pc_val.get(t)
    val_ad = y_ad_val.get(t)
    val_lib = y_lib_val.get(t)

    err_pc = abs(val_pc - y_true) if val_pc is not None else float('nan')
    err_ad = abs(val_ad - y_true) if val_ad is not None else float('nan')
    err_lib = abs(val_lib - y_true) if val_lib is not None else float('nan')

    print(f"{t:<5.1f} | {err_pc:<15.6e} | {err_ad:<15.6e} | {err_lib:<15.6e}")