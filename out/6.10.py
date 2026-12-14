import numpy as np
import cvxpy as cp


def build(data):
    X = np.asarray(data['X'])      # N x n
    y = np.asarray(data['y'])      # N
    l = np.asarray(data['l'])
    u = np.asarray(data['u'])
    N, n = X.shape

    P = cp.Variable((n, n), symmetric=True)
    q = cp.Variable(n)
    r = cp.Variable()

    preds = []
    for i in range(N):
        xi = X[i]
        preds.append(0.5 * cp.sum(cp.multiply(P, np.outer(xi, xi))) + q @ xi + r)
    resid = cp.hstack(preds) - y
    objective = cp.Minimize(cp.sum_squares(resid))

    constraints = {}
    constraints['concave'] = P << 0
    # nondecreasing on box: min over box of (P x + q)_i >= 0 for each i
    for i in range(n):
        worst = q[i] + cp.sum(cp.minimum(cp.multiply(P[i, :], l),
                                         cp.multiply(P[i, :], u)))
        constraints[f'nondecreasing_{i}'] = worst >= 0
    # nonnegative on box: since f nondecreasing, suffices f(l) >= 0
    constraints['nonneg_at_l'] = 0.5 * l @ P @ l + q @ l + r >= 0
    return objective, constraints


def example_data():
    rng = np.random.default_rng(0)
    n, N = 2, 30
    l = np.zeros(n)
    u = np.ones(n)
    X = rng.uniform(l, u, size=(N, n))
    # concave, nonneg, nondecreasing ground truth on [0,1]^2
    P0 = -0.5 * np.eye(n)
    q0 = np.array([1.0, 1.5])
    r0 = 0.1
    y = np.array([0.5 * x @ P0 @ x + q0 @ x + r0 for x in X]) \
        + 0.05 * rng.standard_normal(N)
    return {'X': X, 'y': y, 'l': l, 'u': u}
