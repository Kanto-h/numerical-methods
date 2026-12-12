import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return 2**x + 4*x

def phi(x):
    return -0.25*2**x

eps = [0.1, 0.001, 0.00001]

print("Метод релаксації")
for ep in eps:
    x_old = 10
    iteration = 0
    while True:
        x_new = phi(x_old)
        iteration += 1
        if abs(x_new - x_old) < ep:
            break
        x_old = x_new
    print(f"Точність: {ep} | Корінь: {x_new} | Ітерацій: {iteration}")

print("\n" + "="*50 + "\n")

print("Метод хорд")
for ep in eps:
    a = -10.0
    b = 5.0
    print("Відрізок [", a, b, "]")
    iteration = 0
    while True:
        x_new = a - (f(a) * (b - a)) / (f(b) - f(a))
        iteration += 1
        if abs(f(x_new)) < ep:
            break
        if f(a) * f(x_new) < 0:
            b = x_new
        else:
            a = x_new
    print(f"Точність: {ep} | Корінь: {x_new} | Ітерацій: {iteration}")


x_vals = np.linspace(-3, 2, 400)
y_vals = f(x_vals)

plt.figure(figsize=(10, 6))
plt.plot(x_vals, y_vals, label='f(x) = 2^x + 4x', color='blue', linewidth=2)

plt.axhline(0, color='black', linewidth=1.5)
plt.axvline(0, color='black', linewidth=1.5)
plt.grid(color='gray', linestyle='--', linewidth=0.5, alpha=0.7)

plt.xticks(np.arange(-3, 3, 1))
plt.yticks(np.arange(-10, 10, 1))

plt.axvspan(-2, 1, color='yellow', alpha=0.2, label='Інтервал ізоляції [-2, 1]')

plt.title('Графік функції f(x) = 2^x + 4x')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.ylim(-10, 10)
plt.show()


print("\n" + "="*50 + "\n")


def rel_3(x_start):
    true_root = -0.215374829
    x_old = x_start
    print(f"Метод релаксації (початковий x = {x_start}) ")

    for i in range(1, 4):
        x_new = phi(x_old)
        accuracy = abs(x_new - true_root)
        print(f"Ітерація {i}: x = {x_new} | Відхилення: {accuracy}")
        x_old = x_new

    return x_new

res_rl = rel_3(-1.5)
print("\n" + "="*50 + "\n")


def hord_3(a,b):
    true_root = -0.215374829
    for i in range(1, 4):
        x_new = a - (f(a) * (b - a)) / (f(b) - f(a))
        if f(a) * f(x_new) < 0:
            b = x_new
        else:
            a = x_new
        accuracy = abs(x_new - true_root)
        print(f"Ітерація {i}: a = {a} b = {b} | Відхилення: {accuracy}")
    return x_new

res_hr = hord_3(-2, 1)
print("\n" + "="*50 + "\n")

diff_rl = abs(res_rl - (-0.215374829))
diff_hr = abs(res_hr - (-0.215374829))
if diff_rl < diff_hr:
    print(f"Результат: Метод релаксації точніший на {diff_hr - diff_rl}")
else:
    print(f"Результат: Метод хорд точніший на {diff_rl - diff_hr}")

def f1(x, y):
    return np.sin(x - y) - x * y + 1

def f2(x, y):
    return x**2 - y**2 - 0.75

x = np.linspace(-3, 3, 400)
y = np.linspace(-3, 3, 400)
X, Y = np.meshgrid(x, y)

plt.figure(figsize=(8, 8))
cp1 = plt.contour(X, Y, f1(X, Y), levels=[0], colors='red')
cp2 = plt.contour(X, Y, f2(X, Y), levels=[0], colors='blue')


plt.grid(True, alpha=0.3)
plt.axhline(0, color='black', lw=1)
plt.axvline(0, color='black', lw=1)
plt.title("Графічне визначення коренів системи")
plt.show()


def F(X):
    x, y = X
    return np.array([
        np.sin(x - y) - x * y + 1,
        x ** 2 - y ** 2 - 0.75
    ])


def Jacobian(X):
    x, y = X
    return np.array([
        [np.cos(x - y) - y, -np.cos(x - y) - x],
        [2 * x, -2 * y]
    ])


def newton_system(X0, eps=0.01):
    X = X0
    iteration = 0
    print(f"{'Ітерація'} | {'x'} | {'y'} | {'Помилка'}")
    print("-" * 50)

    while True:
        iteration += 1
        J = Jacobian(X)
        f_val = F(X)

        delta = np.linalg.solve(J, -f_val)
        X_new = X + delta

        error = np.linalg.norm(delta)
        print(f"{iteration} | {X_new[0]} | {X_new[1]} | {error}")

        if error < eps:
            break
        X = X_new

    return X_new


start_point = np.array([1.0, 0.5])
root = newton_system(start_point)

print(f"\nЗнайдений корінь: x = {root[0]}, y = {root[1]}")