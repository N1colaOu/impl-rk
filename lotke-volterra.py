import numpy as np
import matplotlib.pyplot as plt
from impl_rk import impl_rk

def f(t, x):
    c1, c2, d1, d2 = [1, 0.5, 0.1, 1/15]
    x1 = x[0]
    x2 = x[1]
    to_return = np.array([c1 * (1 - d1*x2) * x1,
                          c2 * (d2*x1 - 1) * x2])
    return to_return

x0 = np.array([10, 5])
tol = 1e-10
maxit = 1000
t0 = 0
tend = 30
h = 1e-3

t_plot, y_plot = impl_rk(f, x0, t0, tend, h, tol, maxit)


plt.figure(figsize=(7, 5))
plt.plot(t_plot, y_plot[:, 0], label="Beute Impl")
plt.plot(t_plot, y_plot[:, 1], label="Räuber Impl")
plt.xlabel("t"); plt.legend()
plt.tight_layout(); plt.show()