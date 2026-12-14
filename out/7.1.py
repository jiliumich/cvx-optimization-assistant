import numpy as np
import cvxpy as cp


def build(data):
    A = data['A']
    y = data['y']
    n = A.shape[1]
    x = cp.Variable(n)
    # maximize log-likelihood  <=>  maximize 1^T A x  s.t. A x <= y
    objective = cp.Maximize(cp.sum(A @ x))
    constraints = {
        "residuals_nonnegative (A x <= y)": A @ x <= y,
    }
    return objective, constraints


def example_data():
    rng = np.random.default_rng(0)
    m, n = 50, 3
    A = rng.standard_normal((m, n))
    x_true = np.array([1.0, -2.0, 0.5])
    a = 0.5
    y = A @ x_true + rng.exponential(a, size=m)
    return {'A': A, 'y': y, 'a': a}
