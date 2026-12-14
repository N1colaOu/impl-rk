import scipy.optimize as scp
import numpy as np
import matplotlib.pyplot as plt


def F(x, f, c, h, A, y_cur, t_cur):
    func = np.array([x[0] - f(t_cur + c[0] * h, y_cur + h * A[0] @ x), # idk if its @ or * for the multiplication 
                     x[1] - f(t_cur + c[1] * h, y_cur + h * A[1] @ x)])
    return func

def impl_rk(f, y0, t0, tend, h, tol, maxit):
    n = y0.size
    A = np.array([[0.25, 0.25 - np.sqrt(3)/6],
                [0.25 + np.sqrt(3)/6, 0.25]])
    c = np.array([0.5 - np.sqrt(3)/6, 0.5 + np.sqrt(3)/6])
    b = np.array([0.5, 0.5])

    y_cur = np.atleast_1d(np.asarray(y0, dtype=np.double))
    t_cur = t0
    ts, ys = [t_cur], [y_cur.copy()]
    while tend > t_cur:    
        k = np.zeros((2, y_cur.size))
        k = scp.newton(func=F, tol=tol, maxiter=maxit, x0=k, args=[f, c, h, A, y_cur, t_cur])           
        y_cur = y_cur + h * (b @ k)
        t_cur += h
        ts.append(t_cur); ys.append(y_cur.copy());       
    return np.array(ts), np.array(ys)




