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

x0_arr = np.array([[10, 5], [1, 4], [4, 8]])
tol = 1e-10
maxit = 1000
t0 = 0
tend = 30
h = 1e-3




x = np.linspace(0, 100, 80)
y = np.linspace(0, 100, 80)
X, Y = np.meshgrid(x, y)
x_phase_space = np.vstack((X.reshape(-1),Y.reshape(-1)))
direction = f(0, x_phase_space).T
norms = np.linalg.norm(direction, axis=1)[:, None]
norms[norms < 1e-12] = 1
direction = direction / norms


plt.figure()
plt.quiver(X, Y, direction[:,0], direction[:,1], color='blue')

for x0 in x0_arr:
    t_plot, y_plot = impl_rk(f, x0, t0, tend, h, tol, maxit)
    plt.plot(y_plot[:,0], y_plot[:,1], color='green')

plt.xlabel('x'); plt.ylabel('y')
plt.title('Phasenraum: Vektorfeld')
plt.grid()
plt.show()
