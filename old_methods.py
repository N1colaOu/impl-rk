import numpy as np

def explicit_euler(f, y0, t0, tend, n_steps):
    """Expliziter Euler mit n_steps gleichgroßen Schritten, Rückgabe (t, y)."""
    y0 = np.atleast_1d(np.asarray(y0, dtype=float))
    t = np.linspace(t0, tend, n_steps + 1)
    h = (tend - t0) / n_steps
    y = np.zeros((n_steps + 1, y0.size))
    y[0] = y0
    for n in range(n_steps):
        y[n + 1] = y[n] + h * f(y[n], t[n])          # Gl. (2)
    return t, y


def rk4(f, y0, t0, tend, n_steps):
    """Klassisches Runge-Kutta 4. Ordnung (Butcher-Schema (3))."""
    y0 = np.atleast_1d(np.asarray(y0, dtype=float))
    t = np.linspace(t0, tend, n_steps + 1)
    h = (tend - t0) / n_steps
    y = np.zeros((n_steps + 1, y0.size))
    y[0] = y0
    for n in range(n_steps):
        tn, yn = t[n], y[n]
        k1 = f(yn, tn)
        k2 = f(yn + h / 2 * k1, tn + h / 2)
        k3 = f(yn + h / 2 * k2, tn + h / 2)
        k4 = f(yn + h * k3, tn + h)
        y[n + 1] = yn + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return t, y