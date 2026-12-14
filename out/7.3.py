import numpy as np
import cvxpy as cp


def build(data):
    U = np.asarray(data['U'])      # N x n explanatory variables
    y = np.asarray(data['y'])      # N labels in {0,1}
    N, n = U.shape
    a = cp.Variable(n)
    b = cp.Variable()
    s = 1.0 - 2.0 * y              # +1 for y=0, -1 for y=1
    z = cp.multiply(s, U @ a + b)
    objective = cp.Maximize(cp.sum(cp.log_normcdf(z)))
    constraints = {}               # unconstrained ML problem
    return objective, constraints


def example_data():
    rng = np.random.default_rng(0)
    N, n = 100, 3
    U = rng.standard_normal((N, n))
    a_true = np.array([1.0, -2.0, 0.5])
    b_true = 0.3
    v = rng.standard_normal(N)
    y = (U @ a_true + b_true + v <= 0).astype(float)
    return {'U': U, 'y': y}
