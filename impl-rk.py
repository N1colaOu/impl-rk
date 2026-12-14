import scipy as scp
import numpy as np
import matplotlib.pyplot as plt


def impl_rk(f, y0, t0, tend, h, tol, lam=0.5, max_steps=10**6):

    A = np.array([0.25, 0.25 - np.sqrt(3)/6],
                [0.25 + np.sqrt(3)/6, 0.25], np.double)
    a0 = A[0]
    a1 = A[1]
    c = np.array([0.5 - np.sqrt(3)/6, 0.5 + np.sqrt(3)/6], np.double)
    b = np.array([0.5, 0.5], np.double)

    y_cur = np.atleast_1d(np.asarray(y0, dtype=np.double))
    t_cur = t0
    ts, ys = [t_cur], [y_cur.copy()]
    steps = 0
    while tend > t_cur:    
        k = np.zeros((2, y_cur.size))
        F = np.array([k[0] - f(t_cur + c[0] * h, y_cur + h * a0 @ k), # idk if its @ or * for the multiplication 
                      k[1] - f(t_cur + c[1] * h, y_cur + h * a1 @ k)])
        #k = scp.newton(F, tol, maxit)           
        y_cur = y_cur + h * (b @ k)
        t_cur += h
        ts.append(t_cur); ys.append(y_cur.copy());                     
        steps += 1
        if steps > max_steps:
            raise RuntimeError("zu viele Schritte")
    return np.array(ts), np.array(ys)

