import numpy as np
import matplotlib.pyplot as plt
a_sq = 1.0
L = 1.0
T_end = 0.5

M = 10
dx = L / M

dt = 0.004          
K = int(T_end / dt)

x = np.linspace(0, L, M + 1)
t = np.linspace(0, T_end, K + 1)

u = np.zeros((K + 1, M + 1))

u[0, :] = 30 * np.sqrt(x) + 2

u[:, 0] = 2.0
u[:, -1] = 32.0

r = a_sq * dt / (dx**2)

for k in range(0, K):
    for m in range(1, M):
        u[k+1, m] = u[k, m] + r * (u[k, m-1] - 2*u[k, m] + u[k, m+1])

plt.figure(figsize=(10, 6))

times_to_plot = [0.0, 0.02, 0.05, 0.1, 0.5]

for time_val in times_to_plot:
    k_index = int(time_val / dt)
    plt.plot(x, u[k_index, :], marker='.', label=f't = {time_val} с')

u_st = 30 * x + 2
plt.plot(x, u_st, 'k--', linewidth=2, label='Стаціонарний стан (t → ∞)')

plt.title('Розподіл температури в стержні (Явна різницева схема)')
plt.xlabel('Координата x (м)')
plt.ylabel('Температура u(x,t)')
plt.grid(True)
plt.legend()
plt.show()