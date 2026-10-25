"""Symplectic implicit Runge-Kutta family for non-separable Hamiltonians.

* Gauss-Legendre methods (implicit midpoint = GL1, GL2 order 4, GL3 order 6).
* Compositions of implicit midpoint (= symplectic diagonally implicit RK): Yoshida / Suzuki
  triple-jump style
"""
import warnings
import numpy as np

_S3, _S15 = np.sqrt(3.0), np.sqrt(15.0)

# Butcher tableaux (A, b). Gauss-Legendre: order 2s, symplectic, symmetric, A-stable.
TABLEAUX = {
    "gl1": (np.array([[0.5]]), np.array([1.0])),                                   # implicit midpoint, order 2
    "gl2": (np.array([[1 / 4, 1 / 4 - _S3 / 6],
                      [1 / 4 + _S3 / 6, 1 / 4]]), np.array([0.5, 0.5])),           # order 4
    "gl3": (np.array([[5 / 36, 2 / 9 - _S15 / 15, 5 / 36 - _S15 / 30],
                      [5 / 36 + _S15 / 24, 2 / 9, 5 / 36 - _S15 / 24],
                      [5 / 36 + _S15 / 30, 2 / 9 + _S15 / 15, 5 / 36]]),
            np.array([5 / 18, 4 / 9, 5 / 18])),                                    # order 6
}
TABLEAUX["midpoint"] = TABLEAUX["gl1"]

# Yoshida's 6th-order, 7-stage scheme 
_Y6 = (0.784513610477560, 0.235573213359357, -1.17767998417887)
_Y6 = _Y6 + (1.0 - 2.0 * sum(_Y6),) + _Y6[::-1]


def gl_step(f, y, h, tab, tol=1e-12, max_iter=100, counter=None):
    """One implicit RK step, stage slopes solved by fixed-point iteration.

    K_i = f(y + h sum_j A_ij K_j),   y_next = y + h sum_i b_i K_i.
    Converges when h * Lip(f) * ||A|| < 1. Returns (y_next, n_iter, converged).
    """
    A, b = tab
    s = len(b)
    K = np.tile(np.asarray(f(0.0, y), dtype=float), (s, 1))       # initial guess K_i = f(y)
    nf = 1
    converged = False
    for it in range(1, max_iter + 1):
        Ys = y + h * (A @ K)                                      # (s, m) stage states
        K_new = np.array([f(0.0, Ys[i]) for i in range(s)], dtype=float)
        nf += s
        err = np.max(np.abs(K_new - K))
        K = K_new
        if err < tol * (1.0 + np.max(np.abs(K))):
            converged = True
            break
    if counter is not None:
        counter[0] += nf
    return y + h * (b @ K), it, converged


def _comp_coeffs(order, composition):
    """Sub-step sizes (sum to 1) of the composition raising a 2nd-order base to `order`."""
    if order == 2:
        return (1.0,)
    if order % 2 or order < 2:
        raise ValueError("order must be an even integer >= 2")
    if composition == "yoshida":
        if order != 6:
            raise ValueError("composition='yoshida' is only available for order=6")
        return _Y6
    lower = _comp_coeffs(order - 2, composition)
    if composition == "triple_jump":
        a = 2.0 ** (1.0 / (order - 1))
        gs = (1.0 / (2.0 - a), -a / (2.0 - a), 1.0 / (2.0 - a))
    elif composition == "suzuki":
        a = 4.0 ** (1.0 / (order - 1))
        g = 1.0 / (4.0 - a)
        gs = (g, g, -a / (4.0 - a), g, g)
    else:
        raise ValueError("composition must be 'triple_jump', 'suzuki' or 'yoshida'")
    return tuple(g * l for g in gs for l in lower)


def symplectic_rk(f, tspan, y0, n, method="gl2", order=None, composition="triple_jump",
                  tol=1e-12, max_iter=100, stats=None):
    """Symplectic implicit RK integrator."""
    y0 = np.asarray(y0, dtype=float).ravel()
    h = (tspan[1] - tspan[0]) / float(n)
    t = tspan[0] + h * np.arange(n + 1)
    if method == "composed":
        if order is None:
            raise ValueError("method='composed' needs order=4 or 6")
        gammas, tab = _comp_coeffs(order, composition), TABLEAUX["gl1"]
    elif method in TABLEAUX:
        gammas, tab = (1.0,), TABLEAUX[method]
    else:
        raise ValueError(f"method must be one of {sorted(TABLEAUX)} or 'composed'")

    Y = np.empty((n + 1, y0.size))
    Y[0] = y0
    y, counter, iters, n_fail = y0, [0], [], 0
    for k in range(n):
        tot = 0
        for g in gammas:
            y, it, ok = gl_step(f, y, g * h, tab, tol, max_iter, counter)
            tot += it
            n_fail += not ok
        iters.append(tot)
        Y[k + 1] = y
    if n_fail:
        warnings.warn(f"symplectic_rk[{method}]: fixed-point did not reach tol={tol:g} in {max_iter} "
                      f"iterations on {n_fail} sub-steps (need h*Lip(f) < ~1). Reduce the step.")
    if stats is not None:
        stats.update(iterations=iters, n_f_evals=counter[0], n_not_converged=n_fail, gammas=gammas)
    return t, Y
