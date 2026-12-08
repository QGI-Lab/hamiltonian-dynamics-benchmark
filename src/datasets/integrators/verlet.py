import numpy as np


def verlet(f, tspan, y0, n):
    
    y0 = np.asarray(y0, dtype=float).ravel()
    h = len(y0) // 2
    dt = (tspan[1] - tspan[0]) / float(n)
    t = tspan[0] + dt * np.arange(n + 1)

    y = np.zeros((n + 1, len(y0)))
    y[0] = y0
    q, p = y0[:h].copy(), y0[h:].copy()
    force = f(t[0], y0)[h:]                                   # dp/dt = -dV/dq at q0
    for i in range(n):
        p_half = p + 0.5 * dt * force
        q = q + dt * f(t[i], np.concatenate([q, p_half]))[:h]  # dq/dt = dT/dp at p_half
        force = f(t[i + 1], np.concatenate([q, p_half]))[h:]
        p = p_half + 0.5 * dt * force
        y[i + 1, :h], y[i + 1, h:] = q, p
    return t, y
