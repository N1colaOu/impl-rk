import numpy as np
from impl_rk import impl_rk
import matplotlib.pyplot as plt
from old_methods import rk4, explicit_euler
        
tol = 1e-10
maxit = 1000

f = lambda y, t: t**2 * y ** 2
exact = lambda t: -3 / (1 + t ** 3)
y0, t0, tend = np.array([-3.0]), 0.0, 1.0


def linf_error(t, y):
    return np.max(np.abs(y[:, 0] - exact(t)))

ns = np.unique(np.round(np.logspace(np.log10(2), 3, 10)).astype(int)) # make look cleaner
err_rk4 = [linf_error(*rk4(f, y0, t0, tend, n)) for n in ns]
err_irk = [linf_error(*impl_rk(f, y0, t0, tend, (tend-t0)/n, tol, maxit)) for n in ns]
err_euler = [linf_error(*explicit_euler(f, y0, t0, tend, n)) for n in ns]

ref = lambda p, n_pts, e_pts: e_pts[0] * (ns / n_pts[0]) ** (-p) # make look cleaner

plt.figure(figsize=(7, 5))
plt.loglog(ns, err_rk4, "o-", label="error RK4")
plt.loglog(ns, err_euler, "o-", label="error euler")
plt.loglog(ns, err_irk, "o-", label="error implicit RK")
plt.loglog(ns, ref(4, ns, err_rk4), "k--", label="slope 4")
plt.loglog(ns, ref(1, ns, err_euler) * 2, "k-", label="slope 1")
plt.xlabel("n_steps"); plt.ylabel("Linf error"); plt.legend()
plt.tight_layout()
plt.show()




