# Numerical Methods

Course labs on numerical methods in Python. Each folder is one lab with its own `main.py`.

| Folder | Topic | Methods |
|---|---|---|
| `01-root-finding` | Nonlinear equations | Relaxation method, chord method |
| `02-runge-kutta` | Ordinary differential equations | Explicit and implicit RK4, step size and stability |
| `03-predictor-corrector` | Multistep methods | Adams predictor-corrector, 4th-order Adams method |
| `04-stiff-equations` | Stiff ODEs | Explicit methods, Gear method (BDF, m=3 and m=4), variable step |
| `05-boundary-value-problem` | Boundary value problem | Shooting method, finite differences with the tridiagonal algorithm |
| `06-heat-equation` | Partial differential equations | Explicit finite-difference scheme for heat conduction in a rod |
| `07-adaptive-rkf45` | Course project | Runge-Kutta-Fehlberg 4(5) with adaptive step size |

Each lab compares the numerical solution with the exact one or with `scipy`.
Some labs intentionally use too large a step to show when a method becomes unstable.

## Run

```
pip install -r requirements.txt
cd 01-root-finding
python main.py
```
