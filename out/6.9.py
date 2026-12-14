import numpy as np
import cvxpy as cp


def build(data):
    t = np.asarray(data['t'], dtype=float)
    y = np.asarray(data['y'], dtype=float)
    m = int(data['m'])
    n = int(data['n'])
    alpha = float(data['alpha'])
    beta = float(data['beta'])
    gamma = float(data['gamma'])
    eps = float(data['eps'])
    ngrid = int(data['ngrid'])

    a = cp.Variable(m + 1)
    b = cp.Variable(n)

    # Vandermonde-type matrices
    Pm = np.vander(t, m + 1, increasing=True)                 # k x (m+1)
    Qn = np.vander(t, n + 1, increasing=True)[:, 1:]          # k x n
    grid = np.linspace(alpha, beta, ngrid)
    Gq = np.vander(grid, n + 1, increasing=True)[:, 1:]

    p = Pm @ a
    q = 1 + Qn @ b

    # |p/q - y| <= gamma  <=>  |p - y q| <= gamma q  (q > 0): linear in (a, b)
    constraints = {
        'upper_fit': p - cp.multiply(y, q) <= gamma * q,
        'lower_fit': p - cp.multiply(y, q) >= -gamma * q,
        'denominator_positive_on_grid': 1 + Gq @ b >= eps,
        'denominator_positive_at_data': q >= eps,
    }
    return cp.Minimize(0), constraints


def bisect_range(data):
    y = np.asarray(data['y'], dtype=float)
    # p = 0, q = 1 is feasible with gamma = max|y|
    return (0.0, float(np.max(np.abs(y))) + 1e-6)


def example_data():
    k = 20
    t = np.linspace(0.0, 1.0, k)
    y = 1.0 / (1.0 + t) + 0.01 * np.cos(7 * t)
    return {
        't': t,
        'y': y,
        'm': 2,
        'n': 2,
        'alpha': 0.0,
        'beta': 1.0,
        'gamma': 0.5,
        'eps': 1e-3,
        'ngrid': 100,
    }
