import math
import numpy as np
from scipy.integrate import solve_bvp
import matplotlib
import matplotlib.pyplot as plt

def rk4_step(f1, f2, x, y1, y2, h):
    k1_1 = f1(x, y1, y2)
    k1_2 = f2(x, y1, y2)

    k2_1 = f1(x + h / 2, y1 + h / 2 * k1_1, y2 + h / 2 * k1_2)
    k2_2 = f2(x + h / 2, y1 + h / 2 * k1_1, y2 + h / 2 * k1_2)

    k3_1 = f1(x + h / 2, y1 + h / 2 * k2_1, y2 + h / 2 * k2_2)
    k3_2 = f2(x + h / 2, y1 + h / 2 * k2_1, y2 + h / 2 * k2_2)

    k4_1 = f1(x + h, y1 + h * k3_1, y2 + h * k3_2)
    k4_2 = f2(x + h, y1 + h * k3_1, y2 + h * k3_2)

    y1_new = y1 + (h / 6) * (k1_1 + 2 * k2_1 + 2 * k3_1 + k4_1)
    y2_new = y2 + (h / 6) * (k1_2 + 2 * k2_2 + 2 * k3_2 + k4_2)

    return y1_new, y2_new

def f1_v(x, v1, v2):
    return v2

def f2_v(x, v1, v2):
    return (1 + x ** 2) * v1

def f1_u(x, u1, u2):
    return u2

def f2_u(x, u1, u2):
    return (1 + x ** 2) * u1 + math.sin(x)

x0 = -1.0
x_end = 1.0
h = 0.1
n = int(round((x_end - x0) / h)) + 1

xs = [x0 + i * h for i in range(n)]

v1, v2 = 0.0, 1.0
v_arr = [v1]

u1, u2 = 0.0, 0.0
u_arr = [u1]

for i in range(n - 1):
    x = xs[i]

    v1, v2 = rk4_step(f1_v, f2_v, x, v1, v2, h)
    v_arr.append(v1)

    u1, u2 = rk4_step(f1_u, f2_u, x, u1, u2, h)
    u_arr.append(u1)

v_end = v_arr[-1]
u_end = u_arr[-1]

C = -u_end / v_end

y_arr = [u_arr[i] + C * v_arr[i] for i in range(n)]

print("1. МЕТОД СТРІЛЬБИ")
print(f"Розрахований коефіцієнт C: {C:.6f}")
print("   x    |    y(x)")
print("-" * 18)
for i in range(n):
    print(f"{xs[i]:6.2f} | {y_arr[i]:9.6f}")
print("\n")

h_fd = 0.2
n_fd = int(round((x_end - x0) / h_fd)) + 1
xs_fd = [x0 + i * h_fd for i in range(n_fd)]

alpha = [0.0] * n_fd
beta = [0.0] * n_fd

for i in range(1, n_fd - 1):
    x_i = xs_fd[i]
    a = 1.0
    b = 1.0
    c = -(2.0 + h_fd ** 2 * (1.0 + x_i ** 2))
    d = h_fd ** 2 * math.sin(x_i)

    denom = a * alpha[i] + c
    alpha[i + 1] = -b / denom
    beta[i + 1] = (d - a * beta[i]) / denom

y_fd = [0.0] * n_fd

for i in range(n_fd - 2, -1, -1):
    y_fd[i] = alpha[i + 1] * y_fd[i + 1] + beta[i + 1]

print("2. МЕТОД СКІНЧЕННИХ РІЗНИЦЬ (ПРОГОНКА)")
print("   x    |    y(x)")
print("-" * 18)
for i in range(n_fd):
    print(f"{xs_fd[i]:6.2f} | {y_fd[i]:9.6f}")
print("\n")

def phi1(x):
    return 1.0 - x**2

def phi2(x):
    return x * (1.0 - x**2)

def L_phi1(x):
    return -2.0 - (1.0 + x**2) * (1.0 - x**2)

def L_phi2(x):
    return -6.0 * x - (1.0 + x**2) * (x - x**3)

def f_rhs(x):
    return math.sin(x)

dx = 0.001
n_int = int(round((1.0 - (-1.0)) / dx))
xs_int = [-1.0 + i * dx for i in range(n_int + 1)]

A11_mnk = sum(L_phi1(x) * L_phi1(x) * dx for x in xs_int)
A12_mnk = sum(L_phi1(x) * L_phi2(x) * dx for x in xs_int)
A21_mnk = A12_mnk
A22_mnk = sum(L_phi2(x) * L_phi2(x) * dx for x in xs_int)

B1_mnk = sum(f_rhs(x) * L_phi1(x) * dx for x in xs_int)
B2_mnk = sum(f_rhs(x) * L_phi2(x) * dx for x in xs_int)

det_mnk = A11_mnk * A22_mnk - A12_mnk * A21_mnk
c1_mnk = (B1_mnk * A22_mnk - B2_mnk * A12_mnk) / det_mnk
c2_mnk = (A11_mnk * B2_mnk - A21_mnk * B1_mnk) / det_mnk

y_mnk = [c1_mnk * phi1(x) + c2_mnk * phi2(x) for x in xs_fd]

print("3. МЕТОД НАЙМЕНШИХ КВАДРАТІВ")
print("   x    |  МСР (Прогонка)  |      МНК")
print("-" * 43)
for i in range(len(xs_fd)):
    print(f"{xs_fd[i]:6.2f} | {y_fd[i]:16.6f} | {y_mnk[i]:12.6f}")
print("\n")

A11_gal = sum(L_phi1(x) * phi1(x) * dx for x in xs_int)
A12_gal = sum(L_phi2(x) * phi1(x) * dx for x in xs_int)
A21_gal = sum(L_phi1(x) * phi2(x) * dx for x in xs_int)
A22_gal = sum(L_phi2(x) * phi2(x) * dx for x in xs_int)

B1_gal = sum(f_rhs(x) * phi1(x) * dx for x in xs_int)
B2_gal = sum(f_rhs(x) * phi2(x) * dx for x in xs_int)

det_gal = A11_gal * A22_gal - A12_gal * A21_gal
c1_gal = (B1_gal * A22_gal - B2_gal * A12_gal) / det_gal
c2_gal = (A11_gal * B2_gal - A21_gal * B1_gal) / det_gal

y_gal = [c1_gal * phi1(x) + c2_gal * phi2(x) for x in xs_fd]

print("4. МЕТОД ГАЛЬОРКІНА")
print("   x    |  МСР (Прогонка)  | Метод Гальоркіна")
print("-" * 45)
for i in range(len(xs_fd)):
    print(f"{xs_fd[i]:6.2f} | {y_fd[i]:16.6f} | {y_gal[i]:16.6f}")
print("\n")


h_fem = 0.5
xs_fem_inner = [-0.5, 0.0, 0.5]
n_sys = len(xs_fem_inner)

def N_hat(x, xi, h):
    if xi - h <= x <= xi:
        return (x - (xi - h)) / h
    elif xi < x <= xi + h:
        return ((xi + h) - x) / h
    return 0.0

def dN_hat(x, xi, h):
    if xi - h < x <= xi:
        return 1.0 / h
    elif xi < x < xi + h:
        return -1.0 / h
    return 0.0

A_fem = [[0.0] * n_sys for _ in range(n_sys)]
B_fem = [0.0] * n_sys

for i in range(n_sys):
    xi = xs_fem_inner[i]
    B_fem[i] = sum(-math.sin(x) * N_hat(x, xi, h_fem) * dx for x in xs_int)
    for j in range(n_sys):
        xj = xs_fem_inner[j]
        if abs(i - j) <= 1:
            val = sum((dN_hat(x, xi, h_fem) * dN_hat(x, xj, h_fem) +
                       (1.0 + x**2) * N_hat(x, xi, h_fem) * N_hat(x, xj, h_fem)) * dx for x in xs_int)
            A_fem[i][j] = val

for i in range(n_sys):
    pivot = A_fem[i][i]
    for j in range(i, n_sys):
        A_fem[i][j] /= pivot
    B_fem[i] /= pivot
    for k in range(i + 1, n_sys):
        factor = A_fem[k][i]
        for j in range(i, n_sys):
            A_fem[k][j] -= factor * A_fem[i][j]
        B_fem[k] -= factor * B_fem[i]

c_fem = [0.0] * n_sys
for i in range(n_sys - 1, -1, -1):
    c_fem[i] = B_fem[i]
    for j in range(i + 1, n_sys):
        c_fem[i] -= A_fem[i][j] * c_fem[j]

y_fem = [sum(c_fem[i] * N_hat(x, xs_fem_inner[i], h_fem) for i in range(n_sys)) for x in xs_fd]

print("--- 5. МЕТОД СКІНЧЕННИХ ЕЛЕМЕНТІВ ---")
print("   x    |  МСР (Прогонка)  |       МСЕ        |  Похибка (Δ)")
print("-" * 62)
for i in range(len(xs_fd)):
    diff = abs(y_fd[i] - y_fem[i])
    mark = "*" if abs(xs_fd[i]) in [0.0, 1.0] else " "
    print(f"{xs_fd[i]:6.2f}{mark}| {y_fd[i]:16.6f} | {y_fem[i]:16.6f} | {diff:10.6f}")


def ode_system(x, y):
    dy1 = y[1]
    dy2 = (1 + x**2) * y[0] + np.sin(x)
    return np.vstack((dy1, dy2))

def boundary_conditions(ya, yb):
    return np.array([ya[0] - 0, yb[0] - 0])

x_net = np.linspace(-1, 1, 100)
y_guess = np.zeros((2, x_net.size))
solution = solve_bvp(ode_system, boundary_conditions, x_net, y_guess)

x_exact = np.linspace(-1, 1, 200)
y_exact = solution.sol(x_exact)[0]

xs_fd_arr = np.linspace(-1, 1, 11) # h=0.2
y_exact_points = solution.sol(xs_fd_arr)[0]

print("1. ЕТАЛОННИЙ РОЗВ'ЯЗОК (SciPy solve_bvp)")
print("   x    |    y(x)")
print("-" * 18)
for i in range(len(xs_fd_arr)):
    print(f"{xs_fd_arr[i]:6.2f} | {y_exact_points[i]:9.6f}")
print("\n")

plt.figure(figsize=(10, 7))

plt.plot(x_exact, y_exact, color='black', linewidth=2.5, label='Еталон (SciPy solve_bvp)')

plt.plot(xs_fd, y_fd, marker='o', color='red', linestyle='--', linewidth=1.5, label='Метод скінченних різниць (h=0.2)')
plt.plot(xs_fd, y_gal, marker='s', color='green', linestyle='-.', linewidth=1.5, label='Метод Гальоркіна')
plt.plot(xs_fd, y_fem, marker='^', color='purple', linestyle=':', linewidth=2, label='Метод скінченних елементів (h=0.5)')

plt.axhline(0, color='gray', linewidth=1, linestyle='-')
plt.xlabel('Значення x', fontsize=12)
plt.ylabel('Значення y(x)', fontsize=12)
plt.title("Порівняння чисельних методів з еталонним розв'язком", fontsize=14, fontweight='bold')
plt.legend(loc='lower center', fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

plt.show()

