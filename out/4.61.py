import numpy as np
import cvxpy as cp


def build(data):
    # Part (b): maximize expected profit p*(c^T x + d), p = e^{u}/(1+e^{u}), u = a^T x + b.
    # Taking logs (monotone, profit > 0 on the feasible set):
    #   log p + log(c^T x + d) = u - log(1 + e^u) + log(c^T x + d)
    # This is concave: u is affine, -log(1+e^u) = -log_sum_exp(0, u) is concave,
    # and log(c^T x + d) is concave.
    # (Part (a), maximizing p, is equivalent to maximizing the affine a^T x + b, an LP.)
    a = np.asarray(data['a'], dtype=float)
    b = float(data['b'])
    c = np.asarray(data['c'], dtype=float)
    d = float(data['d'])
    F = np.asarray(data['F'], dtype=float)
    g = np.asarray(data['g'], dtype=float)
    n = a.shape[0]

    x = cp.Variable(n)
    u = a @ x + b
    log_p = u - cp.log_sum_exp(cp.hstack([0, u]))
    objective = cp.Maximize(log_p + cp.log(c @ x + d))
    constraints = {
        "linear_inequalities": F @ x <= g,
    }
    return objective, constraints


def example_data():
    n = 3
    a = np.array([1.0, -0.5, 0.8])
    b = -0.5
    c = np.array([1.0, 2.0, 0.5])
    d = 1.0
    F = np.vstack([np.eye(n), -np.eye(n)])
    g = np.concatenate([np.ones(n), np.zeros(n)])
    return {'a': a, 'b': b, 'c': c, 'd': d, 'F': F, 'g': g}
