import numpy as np
import matplotlib.pyplot as plt
import matplotlib

def rkf45_step(f, t, y, h):
    a21 = 1 / 4
    a31, a32 = 3 / 32, 9 / 32
    a41, a42, a43 = 1932 / 2197, -7200 / 2197, 7296 / 2197
    a51, a52, a53, a54 = 439 / 216, -8, 3680 / 513, -845 / 4104
    a61, a62, a63, a64, a65 = -8 / 27, 2, -3544 / 2565, 1859 / 4104, -11 / 40
    c2, c3, c4, c5, c6 = 1/4, 3/8, 12/13, 1, 1/2
    b1, b2, b3, b4, b5, b6 = 16/135, 0, 6656/12825, 28561/56430, -9/50, 2/55
    b1s, b2s, b3s, b4s, b5s, b6s = 25/216, 0, 1408/2565, 2197/4104, -1/5, 0

    k1 = f(t, y)
    k2 = f(t + c2 * h, y + h * (a21 * k1))
    k3 = f(t + c3 * h, y + h * (a31 * k1 + a32 * k2))
    k4 = f(t + c4 * h, y + h * (a41 * k1 + a42 * k2 + a43 * k3))
    k5 = f(t + c5 * h, y + h * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4))
    k6 = f(t + c6 * h, y + h * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5))

    y_next = y + h * (b1 * k1 + b2 * k2 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
    y_star = y + h * (b1s * k1 + b2s * k2 + b3s * k3 + b4s * k4 + b5s * k5 + b6s * k6)
    error = abs(y_next - y_star)
    return y_next, error

def solve_rkf45(f, t_span, y0, tol=1e-5, h_init=0.1):
    t0, tend = t_span
    t_vals, y_vals, h_vals = [t0], [y0], [h_init]
    t, y, h = t0, y0, h_init
    while t < tend:
        if t + h > tend: h = tend - t
        y_next, error = rkf45_step(f, t, y, h)
        if error <= tol:
            t += h
            y = y_next
            t_vals.append(t)
            y_vals.append(y)
            h_vals.append(h)
        if error == 0: h *= 2
        else:
            q = 0.84 * (tol / error) ** 0.25
            h *= max(0.1, min(4.0, q))
    return np.array(t_vals), np.array(y_vals), np.array(h_vals)

def print_results(t, y, exact_func, title):
    print(f"\n{title}")
    print(f"Загальна кількість кроків: {len(t)}")
    print(f"{'t':>10} | {'Метод RKF45':>15} | {'Аналітичне':>15} | {'Похибка':>12}")
    print("-" * 65)
    indices = np.linspace(0, len(t) - 1, 10, dtype=int)
    for i in indices:
        exact = exact_func(t[i])
        err = abs(y[i] - exact)
        print(f"{t[i]:10.4f} | {y[i]:15.8f} | {exact:15.8f} | {err:12.2e}")

def plot_all(t, y, h, exact_func, task_name):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    t_exact = np.linspace(t[0], t[-1], 500)
    ax1.plot(t_exact, exact_func(t_exact), 'b-', label='Аналітичне')
    ax1.plot(t, y, 'r.', markersize=4, label='RKF45')
    ax1.set_title(f"{task_name}: Порівняння розв'язків")
    ax1.legend()
    ax1.grid(True)
    ax2.plot(t, h, 'g.-', linewidth=0.5, markersize=3)
    ax2.set_yscale('log')
    ax2.set_title(f"{task_name}: Статистика зміни кроку h")
    ax2.set_ylabel("h (log scale)")
    ax2.set_xlabel("t")
    ax2.grid(True, which="both", ls="-", alpha=0.5)
    plt.tight_layout()
    plt.show()

def f1(t, y): return y - t ** 2 + 1
def y1_exact(t): return (t + 1) ** 2 - 0.5 * np.exp(t)
def f2(t, y): return -200 * t * y ** 2
def y2_exact(t): return 1 / (100 * t ** 2 + 1)
def f3(t, y): return -1000 * (y - np.sin(t)) + np.cos(t)
def y3_exact(t): return np.exp(-1000 * t) + np.sin(t)

if __name__ == "__main__":
    t1, y1, h1 = solve_rkf45(f1, [0, 3], 0.5)
    print_results(t1, y1, y1_exact, "РЕЗУЛЬТАТИ: ЗАДАЧА 1 (ГЛАДКА)")
    plot_all(t1, y1, h1, y1_exact, "Задача 1")

    t2, y2, h2 = solve_rkf45(f2, [-3, 3], 1 / 901)
    print_results(t2, y2, y2_exact, "РЕЗУЛЬТАТИ: ЗАДАЧА 2 (ПІК)")
    plot_all(t2, y2, h2, y2_exact, "Задача 2")

    t3, y3, h3 = solve_rkf45(f3, [0, 2], 1.0, tol=1e-4)
    print_results(t3, y3, y3_exact, "РЕЗУЛЬТАТИ: ЗАДАЧА 3 (ЖОРСТКА)")
    plot_all(t3, y3, h3, y3_exact, "Задача 3")      